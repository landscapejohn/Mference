import Foundation
import Metal

/// Runners that can snapshot and restore all per-conversation state at a token
/// boundary.
public protocol CheckpointableRunner: AnyObject {
    func captureCheckpoint(tokenIDs: [Int32]) -> RuntimeCheckpoint?
    func restoreCheckpoint(_ checkpoint: RuntimeCheckpoint) throws
}

/// Prefill `prefixIDs` from an empty state and capture the result, so later
/// prompts beginning with those tokens can resume instead of re-prefilling.
///
/// This exists because Qwen 3.6 keeps 30 of its 40 layers in a recurrent
/// gated-DeltaNet state, which cannot be rewound to an earlier position. The
/// only way to serve a shared prefix is to have captured the state AT that
/// prefix while moving forward through it.
public func buildPrefixCheckpoint(
    producer: any LogitProducer,
    prefixIDs: [Int32],
    prefillConfig: PrefillRuntimeConfig,
    scratch: RawCompletionScratch
) async throws -> RuntimeCheckpoint? {
    guard prefixIDs.count > 1,
          let chunked = producer as? any ChunkedPrefillRunner,
          let checkpointable = producer as? any CheckpointableRunner else { return nil }
    producer.reset()
    _ = try await chunked.prefillChunked(tokens: prefixIDs[...],
                                         startPosition: 0,
                                         outputMode: .logits,
                                         config: prefillConfig,
                                         into: scratch.logits) { _ in }
    return checkpointable.captureCheckpoint(tokenIDs: prefixIDs)
}

/// Restore a checkpoint so a `.resume(cachedPromptTokens:)` completion can
/// prefill only the divergent suffix.
public func restorePrefixCheckpoint(
    producer: any LogitProducer,
    checkpoint: RuntimeCheckpoint
) throws -> Bool {
    guard let checkpointable = producer as? any CheckpointableRunner else { return false }
    try checkpointable.restoreCheckpoint(checkpoint)
    return true
}

/// Length of the shared leading run of two token sequences.
public func commonPrefixLength(_ a: [Int32], _ b: [Int32]) -> Int {
    var i = 0
    let n = min(a.count, b.count)
    while i < n, a[i] == b[i] { i += 1 }
    return i
}
