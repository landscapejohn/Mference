import Foundation
import Metal

/// A restorable snapshot of all per-conversation inference state at a token
/// boundary, so a later prompt sharing this prefix can skip re-prefilling it.
///
/// Qwen 3.6 is a hybrid: 30 of its 40 layers are gated-DeltaNet linear-attention
/// layers holding a *recurrent* state rather than per-token K/V rows. A recurrent
/// state cannot be rewound — it is a running summary, so tokens cannot be
/// un-applied from it. That is why the prompt cache is append-only continuation.
/// Snapshotting sidesteps it: the GDN state is FIXED SIZE (2 MiB per linear
/// layer, ~60 MiB total) no matter how long the prefix is, so capturing it at a
/// prefix boundary is cheap and bounded.
///
/// The 10 full-attention layers additionally need their K/V rows up to
/// `position`. Qwen 3.6 has no sliding-window layers, so that storage is linear
/// with no ring wrap and copies straight out.
public struct RuntimeCheckpoint: @unchecked Sendable {
    /// KV cursor this checkpoint was taken at (== tokenIDs.count).
    public let position: Int
    /// The exact prompt tokens this state corresponds to.
    public let tokenIDs: [Int32]

    let gdnStates: [Data?]
    let gdnConvTails: [Data?]
    let kvK: [Data?]
    let kvV: [Data?]

    public var byteCount: Int {
        let g = gdnStates.compactMap { $0?.count }.reduce(0, +)
            + gdnConvTails.compactMap { $0?.count }.reduce(0, +)
        let k = kvK.compactMap { $0?.count }.reduce(0, +)
            + kvV.compactMap { $0?.count }.reduce(0, +)
        return g + k
    }

    init(position: Int, tokenIDs: [Int32],
         gdnStates: [Data?], gdnConvTails: [Data?],
         kvK: [Data?], kvV: [Data?]) {
        self.position = position
        self.tokenIDs = tokenIDs
        self.gdnStates = gdnStates
        self.gdnConvTails = gdnConvTails
        self.kvK = kvK
        self.kvV = kvV
    }

    /// Longest common prefix between this checkpoint and a candidate prompt.
    public func isPrefix(of ids: [Int32]) -> Bool {
        guard ids.count > position, position > 0 else { return false }
        return ids.prefix(position).elementsEqual(tokenIDs)
    }
}
