import CryptoKit
import Foundation
import Mference

public enum ServerInferenceEvent: Equatable, Sendable {
    case content(String)
    case toolCall(ParsedToolCall)
}

public struct ServerCompletion: Equatable, Sendable {
    public let content: String
    public let toolCalls: [ParsedToolCall]
    public let finishReason: String
    public let usage: OpenAIUsage

    public init(content: String,
                toolCalls: [ParsedToolCall],
                finishReason: String,
                usage: OpenAIUsage) {
        self.content = content
        self.toolCalls = toolCalls
        self.finishReason = finishReason
        self.usage = usage
    }
}

/// A request that has been rendered and measured against the context window.
public struct PreparedGeneration: Sendable {
    public let request: ValidatedChatRequest
    public let promptIDs: [Int32]
    public let needsToolTemplate: Bool

    public init(request: ValidatedChatRequest,
                promptIDs: [Int32] = [],
                needsToolTemplate: Bool = false) {
        self.request = request
        self.promptIDs = promptIDs
        self.needsToolTemplate = needsToolTemplate
    }
}

public protocol ServerInferenceBackend: Sendable {
    /// Everything that can reject a request must happen here, because the
    /// caller commits the response status once `generate` starts: a streaming
    /// request has `200` and the SSE head on the wire by then, and no status
    /// left to send.
    func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration

    func generate(_ prepared: PreparedGeneration,
                  onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void) async throws -> ServerCompletion
}

extension ServerInferenceBackend {
    /// Backends that do not tokenize inherit a pass-through. A backend that
    /// renders a prompt must override this, or `generate` receives no tokens.
    public func prepare(_ request: ValidatedChatRequest) async throws -> PreparedGeneration {
        PreparedGeneration(request: request)
    }
}

public actor ServerCoordinator {
    private struct Waiter {
        let id: UUID
        let continuation: CheckedContinuation<Void, Error>
    }

    private let queueLimit: Int
    private var active = false
    private var waiters: [Waiter] = []
    private var claims = 0
    private var shuttingDown = false

    public init(queueLimit: Int) {
        self.queueLimit = queueLimit
    }

    /// Claims a place, renders, then waits its turn. Rendering stays outside
    /// the gate so it never stalls the request that is generating, but the
    /// place is claimed before it starts: a request the queue has no room for
    /// is turned away without having paid for tokenization first.
    public func run<Rendered: Sendable, T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        render: @escaping @Sendable () async throws -> Rendered,
        _ operation: @escaping @Sendable (Rendered) async throws -> T
    ) async throws -> T {
        try claim()
        let rendered: Rendered
        do {
            rendered = try await render()
        } catch {
            claims -= 1
            throw error
        }
        try await acquire(onQueued: onQueued)
        defer { release() }
        return try await operation(rendered)
    }

    public func run<T: Sendable>(
        onQueued: @escaping @Sendable () -> Void = {},
        _ operation: @escaping @Sendable () async throws -> T
    ) async throws -> T {
        try await run(onQueued: onQueued, render: {}) { _ in try await operation() }
    }

    /// Occupancy is the one generating request plus the queue behind it.
    /// Outstanding claims count towards it from the moment they are taken, so
    /// two requests rendering at once cannot both take the same free place.
    private func claim() throws {
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        let occupancy = (active ? 1 : 0) + waiters.count + claims
        guard occupancy < queueLimit + 1 else { throw ServerRequestError.queueFull }
        claims += 1
    }

    private func acquire(onQueued: @escaping @Sendable () -> Void) async throws {
        // The claim becomes the active slot or a place in the queue.
        claims -= 1
        try Task.checkCancellation()
        guard !shuttingDown else { throw CancellationError() }
        if !active {
            active = true
            return
        }
        onQueued()
        let id = UUID()
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                waiters.append(Waiter(id: id, continuation: continuation))
            }
        } onCancel: {
            Task { await self.cancelWaiter(id) }
        }
        if Task.isCancelled {
            release()
            throw CancellationError()
        }
    }

    private func cancelWaiter(_ id: UUID) {
        guard let index = waiters.firstIndex(where: { $0.id == id }) else { return }
        let waiter = waiters.remove(at: index)
        waiter.continuation.resume(throwing: CancellationError())
    }

    private func release() {
        if waiters.isEmpty {
            active = false
        } else {
            waiters.removeFirst().continuation.resume()
        }
    }

    public func shutdown() {
        shuttingDown = true
        let queued = waiters
        waiters.removeAll()
        for waiter in queued {
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    public var queuedCount: Int { waiters.count }
    public var isActive: Bool { active }
}

public actor ServerModelSession: ServerInferenceBackend {
    /// Chat dialect of the loaded tokenizer; drives request-validation rules.
    public nonisolated let chatDialect: ChatDialect
    /// Family-derived API model identifier used when --model-id is absent.
    public nonisolated var defaultModelID: String {
        switch modelFamily {
        case .gemma4: return "gemma-4-26b-a4b-it"
        case .qwen36: return "qwen3.6-35b-a3b"
        case .qwen38: return "qwen3.8-27b-4bit"
        case .deepseekV4Flash: return "deepseek-v4-flash-2bit-dq"
        case .inklingSmall: return "inkling-small-4bit"
        case .maple: return "maple-preview-2bit-mlx"
        }
    }
    private nonisolated let modelFamily: ModelFamily

    private let context: MetalContext
    private let model: Model
    private let tokenizer: MFTokenizer
    private let runner: any ContinuableLogitProducer
    private let scratch: RawCompletionScratch
    private let prefillConfig: PrefillRuntimeConfig
    private let maxContext: Int
    private let promptCacheMode: ServerPromptCacheMode
    private let promptCacheDomain: ServerPromptCacheDomain
    private var promptCache = ServerPromptCache()

    // Prefix checkpointing. Qwen 3.6 keeps 30 of 40 layers in a recurrent
    // gated-DeltaNet state that cannot be rewound, so the stock prompt cache can
    // only ever EXTEND the last conversation. A checkpoint captures that state at
    // a shared prefix instead (fixed ~60 MiB regardless of prefix length), which
    // is what lets independent requests reuse one long system prompt.
    private var checkpoints: [RuntimeCheckpoint] = []
    private var lastPromptIDs: [Int32] = []
    /// A speculative checkpoint build costs a full extra prefill of the prefix,
    /// so it must not fire on every miss. Only build once the SAME prefix has
    /// been seen on two consecutive requests - that is the signal it is a stable
    /// shared prefix rather than two prompts that merely happen to overlap.
    private var pendingPrefix: [Int32] = []
    private static let minCheckpointPrefix = 32
    /// Each checkpoint costs ~60 MiB of fixed GDN state plus the full-attention
    /// KV rows for its prefix. On an 8 GB host that competes directly with the
    /// routed-expert cache, so the count is deliberately small and tunable.
    private static let checkpointSlots: Int = {
        let raw = ProcessInfo.processInfo.environment["MFERENCE_SERVER_CHECKPOINT_SLOTS"]
        return max(0, Int(raw ?? "") ?? 3)
    }()
    /// Master switch for prefix checkpointing, `MFERENCE_SERVER_CHECKPOINT`.
    ///
    /// Defaults to OFF. Checkpointing only pays for itself when independent
    /// requests share a long prefix - a new chat against the same document, a
    /// regenerate, or two conversations interleaved. A single linear
    /// conversation is already served at 92-94% by the ordinary prompt cache,
    /// because each turn strictly EXTENDS the last and the recurrent
    /// gated-DeltaNet state never has to be rewound. In that pattern the
    /// checkpoint path only ever costs: three requests of warmup before the
    /// first hit, and a full extra prefill whenever a build fires.
    ///
    /// Note `MFERENCE_SERVER_CHECKPOINT_SLOTS=0` is NOT a way to disable this.
    /// It suppresses storing and the tail capture but still lets a speculative
    /// build fire and be thrown away, which is strictly the worst case. Slots=0
    /// is therefore folded into this switch.
    private static let checkpointEnabled: Bool = {
        let raw = (ProcessInfo.processInfo.environment["MFERENCE_SERVER_CHECKPOINT"] ?? "")
            .trimmingCharacters(in: .whitespaces).lowercased()
        let on = ["1", "on", "true", "yes", "enable", "enabled"].contains(raw)
        let enabled = on && checkpointSlots > 0
        let state = enabled ? "enabled, slots=\(checkpointSlots)" : "disabled"
        let line = "[checkpoint] \(state) (MFERENCE_SERVER_CHECKPOINT)\n"
        FileHandle.standardError.write(Data(line.utf8))
        return enabled
    }()

    /// Deepest checkpoint whose tokens lead this prompt. Deepest wins because it
    /// skips the most prefill.
    private func lookupCheckpoint(_ ids: [Int32]) -> RuntimeCheckpoint? {
        checkpoints
            .filter { $0.isPrefix(of: ids) }
            .max(by: { $0.position < $1.position })
    }

    /// Insert most-recently-used first, replacing any entry with the same prefix,
    /// and evict from the tail.
    private func storeCheckpoint(_ checkpoint: RuntimeCheckpoint) {
        guard Self.checkpointSlots > 0 else { return }
        checkpoints.removeAll { $0.tokenIDs == checkpoint.tokenIDs }
        checkpoints.insert(checkpoint, at: 0)
        if checkpoints.count > Self.checkpointSlots {
            checkpoints.removeLast(checkpoints.count - Self.checkpointSlots)
        }
        let mib = Double(checkpoints.reduce(0) { $0 + $1.byteCount }) / 1_048_576
        FileHandle.standardError.write(Data(
            "[checkpoint] slots=\(checkpoints.count)/\(Self.checkpointSlots) resident=\(String(format: "%.0f", mib)) MiB\n".utf8))
    }

    public static func load(modelDirectory: URL,
                            maxContext: Int,
                            promptCacheMode: ServerPromptCacheMode = .singlePrefix) async throws -> ServerModelSession {
        let family = try ManifestReader.peekFamily(directoryURL: modelDirectory)
        let tokenizerFolder = MFTokenizer.tokenizerFolder(forModelDirectory: modelDirectory)
        guard let tokenizerFolder else {
            throw MFTokenizerError.missingToolTemplate
        }
        let templateURL = tokenizerFolder.appendingPathComponent("chat_template.jinja")
        let tokenizer = try await MFTokenizer.load(from: tokenizerFolder, family: family)
        // DeepSeek ships no chat_template.jinja — its chat framing is native
        // Swift — so the prompt-cache identity hashes a pinned constant that
        // changes only when that native render does. Every other dialect
        // still requires the bundled template.
        let templateData: Data
        if FileManager.default.fileExists(atPath: templateURL.path) {
            templateData = try Data(contentsOf: templateURL)
        } else if tokenizer.dialect == .deepseek {
            templateData = Data("native:deepseek:v1".utf8)
        } else {
            throw MFTokenizerError.missingToolTemplate
        }
        let context = try MetalContext()
        let streamingMode = RuntimeConfiguration.defaultExpertStreamingMode(
            for: family,
            expertPoolBytes: try ExpertPoolInspector.poolByteSize(
                directoryURL: modelDirectory),
            coreWeightsBytes: try ExpertPoolInspector.coreWeightsByteSize(
                directoryURL: modelDirectory))
        let configSlots: Int
        switch streamingMode {
        case .pread(let slots): configSlots = slots
        case .resident:
            configSlots = RuntimeConfiguration.allowedExpertCacheSlots.max()!
        }
        // PATCHED: the stock server took RuntimeConfiguration's defaults, which meant
        // prefillChunkTokens=128 and rdadvisePolicy=.off. A 263-token prompt then split
        // into 3 chunks and re-read routed experts on each one. Env-overridable to sweep.
        let tuneEnv = ProcessInfo.processInfo.environment
        let chunkReq = Int(tuneEnv["MFERENCE_SERVER_PREFILL_CHUNK"] ?? "") ?? 2048
        let chunkTok = RuntimeConfiguration.allowedPrefillChunkTokens.contains(chunkReq) ? chunkReq : 2048
        let rdMode = RDAdvicePolicyMode.parse(tuneEnv["MFERENCE_SERVER_RDADVISE"] ?? "bounded")
        let useFusedHead = (tuneEnv["MFERENCE_SERVER_HEAD"] ?? "logits") == "fused"
        let runtime = RuntimeConfiguration(
            expertCacheSlots: configSlots,
            rdadvisePolicy: rdMode,
            prefillChunkTokens: chunkTok,
            forceLogitsHead: !useFusedHead)
        let model = try Model.load(
            directoryURL: modelDirectory,
            device: context.device,
            streamingMode: streamingMode,
            expertCachePolicy: runtime.modelExpertCachePolicy,
            integrityPolicy: (tuneEnv["MFERENCE_SERVER_VERIFY"] == "full-sha256")
                ? .fullSha256 : .sizeCheckTrustedReceipt)
        let forwardRuntime = try ForwardRunnerFactory.make(model: model,
                                                            context: context,
                                                            maxContext: maxContext,
                                                            runtimeConfiguration: runtime)
        let scratch = try RawCompletionScratch(context: context, vocab: model.config.vocabSize,
                                               logitSoftcap: Float(model.config.finalLogitSoftcap))
        let templateDigest = SHA256.hash(data: templateData)
            .map { String(format: "%02x", $0) }
            .joined()
        let runtimeIdentity = [
            String(runtime.expertCacheSlots),
            runtime.expertCachePolicy.rawValue,
            runtime.rdadvisePolicy.rawValue,
            forwardRuntime.prefillConfig.mode.rawValue,
            String(forwardRuntime.prefillConfig.chunkTokens),
            runtime.headPath.rawValue,
        ].joined(separator: ":")
        let runtimeDigest = SHA256.hash(data: Data(runtimeIdentity.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        let promptCacheDomain = ServerPromptCacheDomain(
            modelID: model.modelID,
            sourceSnapshotHash: model.sourceSnapshotHash,
            runtimeProfileHash: runtimeDigest,
            maximumContext: maxContext,
            kvStorage: forwardRuntime.kvStorageMode.rawValue,
            fp16RingEnabled: runtime.fp16RingEnabled,
            templateSHA256: templateDigest)
        return ServerModelSession(context: context,
                                  model: model,
                                  tokenizer: tokenizer,
                                  runner: forwardRuntime.producer,
                                  scratch: scratch,
                                  prefillConfig: forwardRuntime.prefillConfig,
                                  maxContext: maxContext,
                                  promptCacheMode: promptCacheMode,
                                  promptCacheDomain: promptCacheDomain)
    }

    private init(context: MetalContext,
                 model: Model,
                 tokenizer: MFTokenizer,
                 runner: any ContinuableLogitProducer,
                 scratch: RawCompletionScratch,
                 prefillConfig: PrefillRuntimeConfig,
                 maxContext: Int,
                 promptCacheMode: ServerPromptCacheMode,
                 promptCacheDomain: ServerPromptCacheDomain) {
        self.context = context
        self.model = model
        self.tokenizer = tokenizer
        self.chatDialect = tokenizer.dialect
        self.modelFamily = model.config.family
        self.runner = runner
        self.scratch = scratch
        self.prefillConfig = prefillConfig
        self.maxContext = maxContext
        self.promptCacheMode = promptCacheMode
        self.promptCacheDomain = promptCacheDomain
    }

    /// Renders the prompt and checks it against the context window. Runs
    /// before the response status is committed, and touches no generation
    /// state, so it is safe to run while another request is generating.
    public func prepare(_ request: ValidatedChatRequest) throws -> PreparedGeneration {
        let needsToolTemplate = !request.tools.isEmpty
            || request.messages.contains {
                $0.role == .developer || $0.role == .tool || !$0.toolCalls.isEmpty
            }
        let promptIDs: [Int32]
        if needsToolTemplate {
            promptIDs = try tokenizer.encodeToolChat(messages: request.messages, tools: request.tools)
        } else {
            let rendered = try tokenizer.applyChatTemplate(request.messages)
            promptIDs = tokenizer.encode(rendered, addBOS: false)
        }
        guard promptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }
        return PreparedGeneration(request: request,
                                  promptIDs: promptIDs,
                                  needsToolTemplate: needsToolTemplate)
    }

    public func generate(
        _ prepared: PreparedGeneration,
        onEvent: @escaping @Sendable (ServerInferenceEvent) -> Void
    ) async throws -> ServerCompletion {
        let request = prepared.request
        let needsToolTemplate = prepared.needsToolTemplate
        let promptIDs = prepared.promptIDs
        var completed = false
        defer {
            if !completed {
                promptCache.invalidate()
                runner.reset()
            }
        }

        var effectivePromptIDs: [Int32]
        var completionStart: RawCompletionStart
        if promptCacheMode == .singlePrefix {
            switch promptCache.match(
                domain: promptCacheDomain,
                request: request,
                renderedPromptIDs: promptIDs,
                tokenizer: tokenizer) {
            case .miss:
                promptCache.invalidate()
                effectivePromptIDs = promptIDs
                completionStart = .reset
                // The continuation cache missed. Try a prefix checkpoint: either
                // one we already hold, or build one at the longest run this
                // prompt shares with the previous request. Skipped entirely when
                // checkpointing is off, so a miss is just an ordinary prefill.
                if Self.checkpointEnabled {
                    if let checkpoint = lookupCheckpoint(promptIDs) {
                        if (try? restorePrefixCheckpoint(producer: runner,
                                                         checkpoint: checkpoint)) == true {
                            completionStart = .resume(cachedPromptTokens: checkpoint.position)
                        }
                    } else {
                        let shared = commonPrefixLength(promptIDs, lastPromptIDs)
                        let prefix = shared >= Self.minCheckpointPrefix && shared < promptIDs.count
                            ? Array(promptIDs.prefix(shared)) : []
                        let repeated = !prefix.isEmpty && prefix == pendingPrefix
                        pendingPrefix = prefix
                        if repeated {
                            if let built = try? await buildPrefixCheckpoint(
                                producer: runner,
                                prefixIDs: prefix,
                                prefillConfig: prefillConfig,
                                scratch: scratch), built.position == shared {
                                storeCheckpoint(built)
                                completionStart = .resume(cachedPromptTokens: shared)
                            } else {
                                runner.reset()
                            }
                        }
                    }
                }
            case .hit(let effective, let cached):
                effectivePromptIDs = effective
                completionStart = .resume(cachedPromptTokens: cached)
            }
        } else {
            promptCache.invalidate()
            effectivePromptIDs = promptIDs
            completionStart = .reset
        }
        lastPromptIDs = promptIDs
        guard effectivePromptIDs.count < maxContext else {
            throw ServerRequestError.invalid(
                message: "effective prompt exceeds the configured context",
                param: "messages",
                code: "context_length_exceeded")
        }

        var config = request.generationConfig
        config.maxNewTokens = min(
            request.maximumCompletionTokens,
            maxContext - effectivePromptIDs.count)
        config.stopStrings = []

        let decoder = needsToolTemplate || tokenizer.generationPromptStartsInThinking
            ? StructuredAssistantDecoder(
                tokenizer: tokenizer,
                allowedTools: Set(request.tools.map(\.name)),
                startsInThought: tokenizer.generationPromptStartsInThinking)
            : nil
        var stopMatcher = StreamingStopMatcher(stops: request.generationConfig.stopStrings)
        var content = ""
        var calls: [ParsedToolCall] = []
        var decodingError: Error?
        var shouldStop = false

        let result = try await runRawCompletion(
            producer: runner,
            tokenizer: tokenizer,
            promptIds: effectivePromptIDs,
            config: config,
            context: context,
            scratch: scratch,
            prefillConfig: prefillConfig,
            start: completionStart,
            shouldStop: { shouldStop }) { progress in
                guard decodingError == nil else { return }
                do {
                    switch progress {
                    case .prefill:
                        break
                    case .token(_, let tokenID, let delta):
                        let events = if let decoder {
                            try decoder.consume(tokenID: tokenID, delta: delta)
                        } else {
                            delta.isEmpty ? [] : [StructuredAssistantEvent.content(delta)]
                        }
                        for event in events {
                            switch event {
                            case .content(let text):
                                let visible = stopMatcher.push(text)
                                if !visible.isEmpty {
                                    content += visible
                                    onEvent(.content(visible))
                                }
                                if stopMatcher.isStopped { shouldStop = true }
                            case .toolCall(let call):
                                calls.append(call)
                                onEvent(.toolCall(call))
                            }
                        }
                    case .tail(let text):
                        // Flush text must pass through the decoder like any
                        // delta: committing it directly would reorder it
                        // ahead of a withheld DSML-prefix tail and skip
                        // marker scanning.
                        let events = if let decoder {
                            try decoder.consumeFlushedText(text)
                        } else {
                            text.isEmpty ? [] : [StructuredAssistantEvent.content(text)]
                        }
                        for event in events {
                            switch event {
                            case .content(let flushed):
                                let visible = stopMatcher.push(flushed)
                                if !visible.isEmpty {
                                    content += visible
                                    onEvent(.content(visible))
                                }
                                if stopMatcher.isStopped { shouldStop = true }
                            case .toolCall(let call):
                                calls.append(call)
                                onEvent(.toolCall(call))
                            }
                        }
                    }
                } catch {
                    decodingError = error
                    shouldStop = true
                }
        }
        if let decodingError { throw decodingError }
        if let decoder {
            for event in try decoder.finish() {
                if case .content(let text) = event {
                    let visible = stopMatcher.push(text)
                    if !visible.isEmpty {
                        content += visible
                        onEvent(.content(visible))
                    }
                }
            }
        }
        if needsToolTemplate, result.reason == .toolCalls, calls.isEmpty {
            throw GemmaToolCallParserError.malformed
        }
        let tail = stopMatcher.finish()
        if !tail.isEmpty {
            content += tail
            onEvent(.content(tail))
        }
        let reason: String
        if !calls.isEmpty {
            reason = "tool_calls"
        } else if result.reason == .maxTokens {
            reason = "length"
        } else {
            reason = "stop"
        }
        if promptCacheMode == .singlePrefix {
            promptCache.publish(
                domain: promptCacheDomain,
                request: request,
                content: content,
                calls: calls,
                result: result,
                stopStringFiltered: stopMatcher.isStopped)
        }
        // Retain this conversation tail so a later turn of THIS conversation can
        // resume even if other conversations ran in between. The live prompt cache
        // holds only the most recent one; these are copies, so they survive.
        if Self.checkpointEnabled,
           result.kvPosition == result.kvBackedTokenIDs.count,
           result.kvPosition > Self.minCheckpointPrefix,
           let capturable = runner as? any CheckpointableRunner,
           let tailCheckpoint = capturable.captureCheckpoint(
                tokenIDs: result.kvBackedTokenIDs) {
            storeCheckpoint(tailCheckpoint)
        }
        completed = true
        return ServerCompletion(
            content: content,
            toolCalls: calls,
            finishReason: reason,
            usage: OpenAIUsage(promptTokens: result.prefillTokens,
                               completionTokens: result.newTokens,
                               totalTokens: result.prefillTokens + result.newTokens,
                               cachedTokens: result.cachedPromptTokens))
    }
}
