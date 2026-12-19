import fs from 'node:fs';
import {
  HarnessError,
  INVALID_CREDENTIAL_CODE,
  QUOTA_EXCEEDED_CODE,
  ToolCallId,
} from '@deepseek-ai/dsh-llm';
import type {
  GenerateOptions,
  StreamChunk,
  TokenUsage,
} from '@deepseek-ai/dsh-llm';
import { AcpWorkerClient, type AcpAgentCapabilitiesSummary, type AcpNewSessionResult, type AcpStreamCallbacks } from './acp-client.js';
import { resolveAgyBinary, supportsProcessPerSession } from './binary.js';
import type { AgyModelCatalog } from './catalog.js';
import {
  computeToolsFingerprint,
  type LoopbackMcpBridge,
  type McpSessionEndpoint,
} from './mcp-bridge.js';
import {
  MAX_LOSSLESS_PROTOCOL_REPLAY_BYTES,
  buildIncrementalPromptParts,
  buildInitialTurnPromptParts,
  buildLosslessProtocolReplayParts,
  buildMcpToolResultContent,
  computeHistoryPrefixDigest,
  extractReplayMetadata,
  extractSystemPrompt,
  formatHarnessGuidelines,
  isNativeAudioAgyModel,
  planSessionSync,
  type ImageBytesLoader,
} from './session-sync.js';
import {
  cleanupDisposableAgySessionDb,
  convertDshMessagesToAgySteps,
  hydrateAgyConversationDb,
  repairAgyConversationDbTail,
  resolveAgyConversationDbPath,
  splitMessagesForTrajectorySync,
  waitForSqliteWalClear,
} from './trajectory-db.js';
import type {
  AcpPromptPart,
  AcpPromptResponse,
  AcpPromptUsage,
  AgyAdapterLogger,
  AgyReplayMetadata,
  PendingMcpToolCall,
  ResolvedAgyAcpConfig,
} from './types.js';

const MAX_INVALIDATED_ACP_SESSIONS = 64;
const SLOW_SESSION_START_MS = 10_000;

type TurnQueueEvent =
  | { kind: 'thought'; text: string }
  | { kind: 'text'; text: string }
  | { kind: 'tool-batch'; calls: PendingMcpToolCall[] }
  | { kind: 'prompt-done'; response: AcpPromptResponse }
  | { kind: 'error'; error: Error }
  | { kind: 'aborted'; reason: Error };

class AsyncEventQueue<T> {
  readonly #items: T[] = [];
  readonly #waiters: Array<(result: IteratorResult<T>) => void> = [];
  #closed = false;

  push(item: T): void {
    if (this.#closed) return;
    const waiter = this.#waiters.shift();
    if (waiter) {
      waiter({ value: item, done: false });
    } else {
      this.#items.push(item);
    }
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    while (this.#waiters.length > 0) {
      const waiter = this.#waiters.shift()!;
      waiter({ value: undefined as unknown as T, done: true });
    }
  }

  async next(): Promise<IteratorResult<T>> {
    if (this.#items.length > 0) {
      return { value: this.#items.shift()!, done: false };
    }
    if (this.#closed) {
      return { value: undefined as unknown as T, done: true };
    }
    return new Promise<IteratorResult<T>>((resolve) => {
      this.#waiters.push(resolve);
    });
  }
}

export function mapAcpUsageToDsh(usage?: AcpPromptUsage): TokenUsage | undefined {
  if (!usage) return undefined;
  const inputTokens = Math.max(0, Math.round(usage.inputTokens ?? 0));
  const rawOutput = Math.max(0, Math.round(usage.outputTokens ?? 0));
  const cacheReadTokens =
    typeof usage.cachedReadTokens === 'number'
      ? Math.max(0, Math.round(usage.cachedReadTokens))
      : 0;
  const cacheWriteTokens =
    typeof usage.cachedWriteTokens === 'number'
      ? Math.max(0, Math.round(usage.cachedWriteTokens))
      : 0;
  const reasoningTokens =
    typeof usage.thoughtTokens === 'number'
      ? Math.max(0, Math.round(usage.thoughtTokens))
      : undefined;
  const knownPrompt = inputTokens + cacheReadTokens + cacheWriteTokens;
  const rawTotal =
    typeof usage.totalTokens === 'number' ? Math.max(0, Math.round(usage.totalTokens)) : undefined;
  // Preserve @deepseek-ai/dsh-token-meter invariants:
  // `reasoningTokens <= outputTokens` and `totalTokens === knownPrompt + outputTokens`.
  const outputTokens =
    reasoningTokens !== undefined &&
    reasoningTokens > 0 &&
    rawTotal !== undefined &&
    rawTotal === knownPrompt + rawOutput + reasoningTokens
      ? rawOutput + reasoningTokens
      : Math.max(rawOutput, reasoningTokens ?? 0);
  const totalTokens = knownPrompt + outputTokens;

  return {
    inputTokens,
    outputTokens,
    totalTokens,
    cacheReadTokens,
    cacheWriteTokens,
    ...(typeof reasoningTokens === 'number' ? { reasoningTokens } : {}),
  };
}

export const IMPLICIT_CACHE_TTL_MS = 3_300_000;
export const MAX_EMPTY_OUTPUT_RETRIES = 2;

function mergeContinuationUsage(
  finalUsage: TokenUsage | undefined,
  priorOutputTokens: number,
  priorReasoningTokens: number,
  fallbackUsage: TokenUsage | undefined,
): TokenUsage | undefined {
  if (!finalUsage) {
    if (!fallbackUsage) return undefined;
    if (priorOutputTokens <= fallbackUsage.outputTokens) return fallbackUsage;
    const promptTokens =
      fallbackUsage.inputTokens +
      (fallbackUsage.cacheReadTokens ?? 0) +
      (fallbackUsage.cacheWriteTokens ?? 0);
    const outputTokens = priorOutputTokens;
    const reasoningTokens =
      fallbackUsage.reasoningTokens !== undefined || priorReasoningTokens > 0
        ? Math.min(outputTokens, priorReasoningTokens)
        : undefined;
    return {
      ...fallbackUsage,
      outputTokens,
      totalTokens: promptTokens + outputTokens,
      ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
    };
  }
  if (priorOutputTokens <= 0 && priorReasoningTokens <= 0) {
    return finalUsage;
  }
  const promptTokens =
    finalUsage.inputTokens +
    (finalUsage.cacheReadTokens ?? 0) +
    (finalUsage.cacheWriteTokens ?? 0);
  const outputTokens = finalUsage.outputTokens + priorOutputTokens;
  const hasReasoning =
    typeof finalUsage.reasoningTokens === 'number' || priorReasoningTokens > 0;
  const reasoningTokens = hasReasoning
    ? Math.min(outputTokens, (finalUsage.reasoningTokens ?? 0) + priorReasoningTokens)
    : undefined;
  return {
    ...finalUsage,
    outputTokens,
    totalTokens: promptTokens + outputTokens,
    ...(reasoningTokens !== undefined ? { reasoningTokens } : {}),
  };
}

export interface InFlightTurnUsageState {
  emittedInput: number;
  emittedOutput: number;
  emittedCacheRead: number;
  emittedCacheWrite: number;
  emittedReasoning: number;
  emittedSteps: number;
  heuristicEmittedSteps: number;
  toolBatchCount: number;
  pendingStepUsed?: number;
  lastStepUsed?: number;
  authoritativeLastStepUsed?: number;
  finalStepObservedUsed?: number;
  compactionDetected?: boolean;
  estimatedPrevTotalTokens?: number;
  pendingInputDeltaTokens?: number;
}

export function createInFlightTurnUsageState(): InFlightTurnUsageState {
  return {
    emittedInput: 0,
    emittedOutput: 0,
    emittedCacheRead: 0,
    emittedCacheWrite: 0,
    emittedReasoning: 0,
    emittedSteps: 0,
    heuristicEmittedSteps: 0,
    toolBatchCount: 0,
  };
}

function estimatePromptPartsTokens(parts: readonly { type: string; text?: string }[]): number {
  let chars = 0;
  for (const part of parts) {
    if (part.type === 'text' && part.text) {
      chars += part.text.length;
    } else {
      chars += 1024;
    }
  }
  return Math.max(1, Math.ceil(chars / 4));
}

/**
 * Estimate single-step `TokenUsage` for an intermediate tool-calling step (`j < K`)
 * from ACP's real-time `usage_update.used` count (or prompt-delta fallback when omitted)
 * so DSH's context-occupancy meter reflects single-step context pressure while preserving
 * exact end-of-turn cumulative billing and cache-hit ratios.
 */
export function estimateIntermediateStepUsage(opts: {
  stepUsedTokens: number;
  emittedOutputChars: number;
  emittedThoughtChars?: number;
  cachedPromptBaseline: number;
  authoritative?: boolean;
}): { usage: TokenUsage; nextCachedPromptBaseline: number; compacted: boolean } {
  const stepUsed = Math.max(0, Math.round(opts.stepUsedTokens));
  const estOutput =
    stepUsed === 0
      ? 0
      : Math.min(
          Math.floor(stepUsed * 0.25),
          Math.max(1, Math.ceil(Math.max(0, opts.emittedOutputChars) / 4)),
        );
  const thoughtChars = Math.max(0, opts.emittedThoughtChars ?? 0);
  const totalOutChars = Math.max(1, opts.emittedOutputChars);
  const estReasoning =
    thoughtChars > 0 && estOutput > 0
      ? Math.min(estOutput, Math.max(1, Math.round((estOutput * thoughtChars) / totalOutChars)))
      : 0;
  const stepPrompt = Math.max(0, stepUsed - estOutput);
  const baseline = Math.max(0, Math.round(opts.cachedPromptBaseline));

  // Detect mid-session / mid-turn internal `agy` `CHECKPOINT` compaction where prompt size
  // drops sharply (>30% drop from a >=16k baseline): the compacted summary invalidates the
  // old prefix cache on its first step and establishes `stepPrompt` as the new baseline.
  const compacted =
    baseline >= 16_000 && stepPrompt > 0 && stepPrompt < Math.floor(baseline * 0.7);
  const stepCacheRead = compacted ? 0 : Math.min(stepPrompt, baseline);
  const stepInput = stepPrompt - stepCacheRead;
  // When `stepUsedTokens` came from an authoritative `usage_update` frame, anchor directly to
  // `stepPrompt` so any prior heuristic overshoot cannot ratchet `#cachedPromptBaseline` upward.
  const nextCachedPromptBaseline =
    compacted || opts.authoritative ? stepPrompt : Math.max(baseline, stepPrompt);

  return {
    usage: {
      inputTokens: stepInput,
      outputTokens: estOutput,
      totalTokens: stepPrompt + estOutput,
      cacheReadTokens: stepCacheRead,
      cacheWriteTokens: 0,
      ...(opts.emittedThoughtChars !== undefined ? { reasoningTokens: estReasoning } : {}),
    },
    nextCachedPromptBaseline,
    compacted,
  };
}

/**
 * Reconcile ACP's cumulative `session/prompt` end-of-turn usage against intermediate
 * step usages emitted during tool loops so that:
 * 1. Across steps `1..K`, `sum(step.usage)` equals ACP's cumulative turn totals (including cache hit %);
 * 2. Final step `K` reports only step `K`'s single-step prompt size (avoiding `K × context` 100% spikes).
 */
export function reconcileFinalStepUsage(
  rawUsage: AcpPromptUsage | undefined,
  turnState: InFlightTurnUsageState | undefined,
): { usage: TokenUsage | undefined; nextCachedPromptBaseline: number } {
  const full = mapAcpUsageToDsh(rawUsage);
  if (!full) {
    return { usage: undefined, nextCachedPromptBaseline: 0 };
  }

  const fullCacheRead = full.cacheReadTokens ?? 0;
  const fullCacheWrite = full.cacheWriteTokens ?? 0;
  const fullInput = full.inputTokens;
  const fullOutput = full.outputTokens;
  const fullPrompt = fullInput + fullCacheRead + fullCacheWrite;
  const totalSteps = (turnState?.toolBatchCount ?? 0) + 1;

  if (!turnState || totalSteps <= 1) {
    // Even with zero MCP tool batches, `agy` can execute hidden internal steps (e.g., built-in
    // `read_file` for native `<hush-audio>` or an internal `CHECKPOINT`) whose cumulative prompt
    // totals are ~2x the true single-step context window. Anchor to ACP's live `usage_update`
    // whenever `fullPrompt` spikes >1.35x above the observed single-step prompt.
    const observedPrompt =
      turnState?.finalStepObservedUsed && turnState.finalStepObservedUsed > 0
        ? Math.max(0, Math.round(turnState.finalStepObservedUsed - fullOutput))
        : undefined;
    if (
      observedPrompt !== undefined &&
      observedPrompt >= 8_000 &&
      fullPrompt > Math.round(observedPrompt * 1.35)
    ) {
      const scale = observedPrompt / fullPrompt;
      const stepCacheRead = Math.round(fullCacheRead * scale);
      const stepCacheWrite = Math.round(fullCacheWrite * scale);
      const stepInput = Math.max(0, observedPrompt - stepCacheRead - stepCacheWrite);
      return {
        usage: {
          ...full,
          inputTokens: stepInput,
          cacheReadTokens: stepCacheRead,
          cacheWriteTokens: stepCacheWrite,
          totalTokens: observedPrompt + fullOutput,
        },
        nextCachedPromptBaseline: observedPrompt,
      };
    }
    return {
      usage: full,
      nextCachedPromptBaseline: fullPrompt,
    };
  }

  if (turnState.emittedSteps === 0) {
    const targetPrompt =
      turnState.lastStepUsed && turnState.lastStepUsed > 0
        ? Math.min(
            fullPrompt,
            Math.max(0, Math.round(turnState.lastStepUsed - fullOutput / totalSteps)),
          )
        : Math.round(fullPrompt / totalSteps);
    const scale = fullPrompt > 0 ? targetPrompt / fullPrompt : 0;
    const stepCacheRead = Math.round(fullCacheRead * scale);
    const stepCacheWrite = Math.round(fullCacheWrite * scale);
    const stepInput = Math.max(0, targetPrompt - stepCacheRead - stepCacheWrite);
    const stepOutput = Math.round(fullOutput / totalSteps);
    const stepReasoning =
      typeof full.reasoningTokens === 'number'
        ? Math.min(stepOutput, Math.round(full.reasoningTokens / totalSteps))
        : undefined;
    return {
      usage: {
        inputTokens: stepInput,
        outputTokens: stepOutput,
        totalTokens: targetPrompt + stepOutput,
        cacheReadTokens: stepCacheRead,
        cacheWriteTokens: stepCacheWrite,
        ...(stepReasoning !== undefined ? { reasoningTokens: stepReasoning } : {}),
      },
      nextCachedPromptBaseline: targetPrompt,
    };
  }

  const remOutput = Math.max(0, fullOutput - turnState.emittedOutput);
  const finalObservedPrompt =
    turnState.finalStepObservedUsed && turnState.finalStepObservedUsed > 0
      ? Math.max(0, Math.round(turnState.finalStepObservedUsed - remOutput))
      : undefined;

  const emittedPrompt =
    turnState.emittedInput + turnState.emittedCacheRead + turnState.emittedCacheWrite;
  const missedIntermediateSteps = Math.max(0, turnState.toolBatchCount - turnState.emittedSteps);
  let targetPrompt = Math.max(0, fullPrompt - emittedPrompt);
  if (missedIntermediateSteps > 0) {
    targetPrompt =
      turnState.lastStepUsed && turnState.lastStepUsed > 0
        ? Math.min(targetPrompt, Math.round(turnState.lastStepUsed))
        : Math.round(targetPrompt / (missedIntermediateSteps + 1));
  }
  // If `agy` executed a hidden internal step during the turn (e.g., an internal `CHECKPOINT`
  // summarization call OR a built-in `read_file` call for `<hush-audio>` that bypasses the MCP
  // bridge), `fullPrompt - emittedPrompt` includes that hidden step's full context alongside the
  // final step (~2x context spike). Clamp to the single-step reference when a genuine cliff or
  // >1.35x hidden-step spike is detected, while preserving 100% exact totals on normal turns.
  const avgEmittedStepPrompt =
    turnState.emittedSteps > 0 ? emittedPrompt / turnState.emittedSteps : 0;
  const referenceStepCap =
    finalObservedPrompt !== undefined && finalObservedPrompt > 0
      ? finalObservedPrompt
      : turnState.authoritativeLastStepUsed && turnState.authoritativeLastStepUsed > remOutput
        ? Math.round(turnState.authoritativeLastStepUsed - remOutput)
        : undefined;
  const checkpointCliff =
    Boolean(turnState.compactionDetected) ||
    (avgEmittedStepPrompt >= 16_000 &&
      finalObservedPrompt !== undefined &&
      finalObservedPrompt > 0 &&
      finalObservedPrompt < Math.floor(avgEmittedStepPrompt * 0.7));
  const hiddenInternalStepSpike =
    turnState.heuristicEmittedSteps === 0 &&
    referenceStepCap !== undefined &&
    referenceStepCap >= 8_000 &&
    targetPrompt > Math.round(referenceStepCap * 1.35);
  if (
    referenceStepCap !== undefined &&
    referenceStepCap > 0 &&
    ((checkpointCliff && targetPrompt > Math.round(referenceStepCap * 1.25)) ||
      hiddenInternalStepSpike)
  ) {
    targetPrompt = referenceStepCap;
  }

  let remInput = Math.max(0, fullInput - turnState.emittedInput);
  let remCacheRead = Math.max(0, fullCacheRead - turnState.emittedCacheRead);
  let remCacheWrite = Math.max(0, fullCacheWrite - turnState.emittedCacheWrite);
  const remPromptSum = remInput + remCacheRead + remCacheWrite;

  if (remPromptSum > targetPrompt && remPromptSum > 0) {
    const scale = targetPrompt / remPromptSum;
    remCacheRead = Math.round(remCacheRead * scale);
    remCacheWrite = Math.round(remCacheWrite * scale);
    remInput = Math.max(0, targetPrompt - remCacheRead - remCacheWrite);
  }

  // Prevent final-step `pressureTokens` from collapsing to 0 when intermediate heuristic sub-steps
  // (e.g. split tool dispatches or mid-turn checkpoint resets) already over-emitted cumulative buckets.
  const referenceSingleStepPrompt =
    finalObservedPrompt ??
    (turnState.lastStepUsed && turnState.lastStepUsed > remOutput
      ? Math.round(turnState.lastStepUsed - remOutput)
      : 0);
  if (
    referenceSingleStepPrompt > 0 &&
    remInput + remCacheRead + remCacheWrite < Math.floor(referenceSingleStepPrompt * 0.5)
  ) {
    const cacheReadShare = fullPrompt > 0 ? fullCacheRead / fullPrompt : 0;
    const cacheWriteShare = fullPrompt > 0 ? fullCacheWrite / fullPrompt : 0;
    remCacheRead = Math.round(referenceSingleStepPrompt * cacheReadShare);
    remCacheWrite = Math.round(referenceSingleStepPrompt * cacheWriteShare);
    remInput = Math.max(0, referenceSingleStepPrompt - remCacheRead - remCacheWrite);
  }

  const stepPrompt = remInput + remCacheRead + remCacheWrite;
  const remReasoning =
    typeof full.reasoningTokens === 'number'
      ? Math.min(remOutput, Math.max(0, full.reasoningTokens - turnState.emittedReasoning))
      : turnState.emittedSteps > 0
        ? 0
        : undefined;

  const observedFinalPrompt =
    finalObservedPrompt && finalObservedPrompt > 0
      ? finalObservedPrompt
      : turnState.lastStepUsed && turnState.lastStepUsed > remOutput
        ? Math.max(stepPrompt, Math.round(turnState.lastStepUsed - remOutput))
        : stepPrompt;

  return {
    usage: {
      inputTokens: remInput,
      outputTokens: remOutput,
      totalTokens: stepPrompt + remOutput,
      cacheReadTokens: remCacheRead,
      cacheWriteTokens: remCacheWrite,
      ...(remReasoning !== undefined ? { reasoningTokens: remReasoning } : {}),
    },
    nextCachedPromptBaseline: stepPrompt > 0 || fullCacheRead > 0 ? observedFinalPrompt : 0,
  };
}

const TRANSPORT_CONTROL_TIMEOUT_RE =
  /ACP RPC '(?:initialize|session\/new|session\/load)' timed out/i;
const TRANSPORT_DEAD_PROCESS_RE =
  /Antigravity (?:CLI exited unexpectedly|stdin error)|dsh-agy-native: (?:worker is not running|cannot write to closed worker|worker client already closed)/i;

/**
 * Determine whether an error indicates a broken/unauthenticated/stale ACP transport that
 * should be detached and replaced on the next turn (never triggers on user aborts, 429 quota,
 * or 403 policy rejections).
 */
export function isTransportRecycleError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return false;
  if (error instanceof HarnessError) {
    if (error.code === INVALID_CREDENTIAL_CODE) return true;
    if (error.code === QUOTA_EXCEEDED_CODE || error.code === 'INVALID_ARGS') return false;
  }
  if (error instanceof Error && error.name === 'AbortError') return false;
  const message = error instanceof Error ? error.message : String(error ?? '');
  if (!message) return false;
  if (TRANSPORT_CONTROL_TIMEOUT_RE.test(message) || TRANSPORT_DEAD_PROCESS_RE.test(message)) {
    return true;
  }
  return /\bUNAUTHENTICATED\b/i.test(message);
}

/** Owns one ACP transport, including initialization, crash replacement, and drain-safe recycling. */
class SharedTransport {
  #client?: AcpWorkerClient;
  #opening?: Promise<AcpWorkerClient>;
  readonly #activeLeases = new Map<AcpWorkerClient, number>();
  readonly #tainted = new Set<AcpWorkerClient>();
  #closed = false;

  async get(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    if (this.#closed) throw new Error('ACP transport disposed');
    if (this.#opening) return this.#opening;
    if (this.#client?.alive && !this.#tainted.has(this.#client)) return this.#client;
    this.#opening = this.#open(cfg).finally(() => { this.#opening = undefined; });
    return this.#opening;
  }

  acquireLease(client: AcpWorkerClient): () => Promise<void> {
    this.#activeLeases.set(client, (this.#activeLeases.get(client) ?? 0) + 1);
    let released = false;
    return async () => {
      if (released) return;
      released = true;
      const next = (this.#activeLeases.get(client) ?? 1) - 1;
      if (next > 0) {
        this.#activeLeases.set(client, next);
        return;
      }
      this.#activeLeases.delete(client);
      if (this.#tainted.has(client) || this.#closed) {
        this.#tainted.delete(client);
        if (this.#client === client) this.#client = undefined;
        await client.dispose().catch(() => {});
      }
    };
  }

  /** Detach an unhealthy client so new turns spawn fresh while active sibling turns drain safely. */
  async taintAndDetach(client: AcpWorkerClient | undefined): Promise<boolean> {
    if (!client) return false;
    const wasCurrent = this.#client === client;
    if (wasCurrent) {
      this.#client = undefined;
    }
    this.#tainted.add(client);
    if ((this.#activeLeases.get(client) ?? 0) === 0) {
      this.#tainted.delete(client);
      await client.dispose().catch(() => {});
    }
    return wasCurrent || !client.alive;
  }

  async #open(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    const prev = this.#client;
    if (prev && !this.#tainted.has(prev) && (this.#activeLeases.get(prev) ?? 0) === 0) {
      this.#client = undefined;
      await prev.dispose().catch(() => {});
    }
    const agyPath = resolveAgyBinary(cfg.agyPath);
    const client = new AcpWorkerClient({
      agyPath,
      cwd: cfg.workingDirectory,
      startupTimeoutMs: cfg.startupTimeoutMs,
      extraArgs: await supportsProcessPerSession(agyPath) ? ['--process-per-session'] : [],
    });
    this.#client = client;
    try {
      await client.start();
      return client;
    } catch (error) {
      if (this.#client === client) this.#client = undefined;
      await client.dispose().catch(() => {});
      throw error;
    }
  }

  async dispose(): Promise<void> {
    this.#closed = true;
    await this.#opening?.catch(() => {});
    const toDispose = new Set<AcpWorkerClient>();
    if (this.#client) toDispose.add(this.#client);
    for (const c of this.#tainted) toDispose.add(c);
    for (const c of this.#activeLeases.keys()) toDispose.add(c);
    this.#client = undefined;
    this.#tainted.clear();
    this.#activeLeases.clear();
    await Promise.allSettled([...toDispose].map((c) => c.dispose()));
  }
}

/** Session-local stream, bridge and replay state. */
export class SessionRuntime {
  readonly id: string;
  readonly #getConfig: () => ResolvedAgyAcpConfig;
  readonly #mcpBridge: LoopbackMcpBridge;
  readonly #catalog: AgyModelCatalog;
  readonly #loadImage?: ImageBytesLoader;
  readonly #logger?: AgyAdapterLogger;
  readonly #invalidatedAcpSessionIds = new Set<string>();
  /** Tracks an active session that hit silent AGY CHECKPOINT mid-tool-loop so abort still invalidates it. */
  #divergedInFlightSessionId?: string;

  readonly #transport: SharedTransport;
  readonly #ownsTransport: boolean;
  readonly #disposableSlot: boolean;
  readonly #onIdle?: () => void;
  #client?: AcpWorkerClient;
  #endpoint?: McpSessionEndpoint;
  #activeAcpSessionId?: string;
  #ownedDisposableSessionId?: string;
  #activeRawModelId?: string;
  #lastToolsFingerprint?: string;
  #lastHistoryPrefixDigest?: string;
  #cachedPromptBaseline = 0;
  #inFlightPrompt?: Promise<AcpPromptResponse>;
  #inFlightPromptLease?: () => Promise<void>;
  #inFlightTurnUsage?: InFlightTurnUsageState;

  #busy = false;
  #lastUsedAt = Date.now();
  #idleTimer?: NodeJS.Timeout;
  #boundKey?: string;

  constructor(opts: {
    id: string;
    transport?: SharedTransport;
    disposable?: boolean;
    onIdle?: () => void;
    getConfig: () => ResolvedAgyAcpConfig;
    mcpBridge: LoopbackMcpBridge;
    catalog: AgyModelCatalog;
    loadImage?: ImageBytesLoader;
    logger?: AgyAdapterLogger;
  }) {
    this.id = opts.id;
    this.#transport = opts.transport ?? new SharedTransport();
    this.#ownsTransport = !opts.transport;
    this.#disposableSlot = Boolean(opts.disposable);
    this.#onIdle = opts.onIdle;
    this.#getConfig = opts.getConfig;
    this.#mcpBridge = opts.mcpBridge;
    this.#catalog = opts.catalog;
    this.#loadImage = opts.loadImage;
    this.#logger = opts.logger;
  }

  async #cleanupDisposableDb(sessionId: string | undefined, reason: string): Promise<void> {
    if (!sessionId) return;
    const res = await cleanupDisposableAgySessionDb(sessionId);
    if (res.error) {
      this.#logger?.warn?.(
        '[%s] disposable_db_cleanup_failed: sid=%s reason=%s error=%s',
        this.id,
        sessionId,
        reason,
        res.error,
      );
    }
  }

  #invalidateAcpSession(sessionId: string | undefined, reason: string): void {
    if (!sessionId) return;
    this.#invalidatedAcpSessionIds.delete(sessionId);
    this.#invalidatedAcpSessionIds.add(sessionId);
    while (this.#invalidatedAcpSessionIds.size > MAX_INVALIDATED_ACP_SESSIONS) {
      const oldest = this.#invalidatedAcpSessionIds.values().next().value;
      if (oldest === undefined) break;
      this.#invalidatedAcpSessionIds.delete(oldest);
    }
    this.#logger?.warn?.(
      '[%s] invalidated ACP session %s (%s)',
      this.id,
      sessionId,
      reason,
    );
  }

  get busy(): boolean {
    return this.#busy;
  }

  get hasPendingToolTurn(): boolean {
    return Boolean(this.#inFlightPrompt && (this.#endpoint?.pendingCount ?? 0) > 0);
  }

  get lastUsedAt(): number {
    return this.#lastUsedAt;
  }

  get boundKey(): string | undefined {
    return this.#boundKey;
  }

  setBoundKey(key: string | undefined): void {
    this.#boundKey = key;
  }

  get activeAcpSessionId(): string | undefined {
    return this.#activeAcpSessionId;
  }

  /** Ensure `agy` is started and fetch catalog models via a lightweight probe session if needed. */
  async probeCatalog(): Promise<AcpAgentCapabilitiesSummary> {
    const cfg = this.#getConfig();
    const client = await this.#ensureClient(cfg);
    const releaseLease = this.#transport.acquireLease(client);
    try {
      const caps = await client.start();
      await this.#ensureCatalog(client, cfg);
      this.#scheduleIdleTimer(cfg.idleTtlMs);
      return caps;
    } catch (err) {
      if (isTransportRecycleError(err)) {
        this.#logger?.warn?.(
          '[%s] transport_recycled: detaching unhealthy ACP transport after probe error: %s',
          this.id,
          err instanceof Error ? err.message : String(err),
        );
        await this.#transport.taintAndDetach(client);
      }
      throw err;
    } finally {
      await releaseLease();
    }
  }

  async *streamTurn(options: GenerateOptions<string>): AsyncGenerator<StreamChunk> {
    if (options.signal?.aborted) {
      if (this.#divergedInFlightSessionId) {
        const divergedSid = this.#divergedInFlightSessionId;
        this.#divergedInFlightSessionId = undefined;
        this.#invalidateAcpSession(divergedSid, 'agy_checkpoint_diverged');
        this.#endpoint?.dispose();
        this.#endpoint = undefined;
        await this.#abortInFlightTurn(true);
      }
      throw options.signal.reason ?? new Error('Request aborted before start');
    }

    this.#clearIdleTimer();
    this.#busy = true;
    const now = Date.now();
    // Cloud Code implicit prompt caches on warm ACP sessions routinely survive 15–55 minutes.
    // Clearing at 4.5 minutes caused irreversible `uncachedInputTokens` spikes on step 1 of resumed loops.
    if (now - this.#lastUsedAt > IMPLICIT_CACHE_TTL_MS) {
      this.#cachedPromptBaseline = 0;
    }
    this.#lastUsedAt = now;

    const cfg = this.#getConfig();
    // A pending tool continuation belongs to the model that started the prompt.
    let targetRawModelId: string;
    const toolsFp = computeToolsFingerprint(options.tools);
    const systemPrompt = extractSystemPrompt(options.messages, options.system);
    let leasedClient: AcpWorkerClient | undefined;
    let releaseTurnLease: (() => Promise<void>) | undefined;

    try {
      const client = await this.#ensureClient(cfg);
      leasedClient = client;
      releaseTurnLease = this.#transport.acquireLease(client);

      const turnStartedAt = Date.now();
      let sessionOpMs = 0;
      let agyCheckpointDiverged =
        Boolean(this.#divergedInFlightSessionId && this.#divergedInFlightSessionId === this.#activeAcpSessionId);
      let preTurnBaseline = this.#cachedPromptBaseline;

      const isEphemeral = options.purpose === 'ephemeral';
      const pendingIds = this.#endpoint?.getDispatchedCallIds() ?? new Set<string>();
      const rawSyncPlan = planSessionSync({
        messages: options.messages,
        explicitSystem: options.system,
        activeAcpSessionId: this.#activeAcpSessionId,
        lastToolsFingerprint: this.#lastToolsFingerprint,
        currentToolsFingerprint: toolsFp,
        lastHistoryPrefixDigest: this.#lastHistoryPrefixDigest,
        pendingToolCallIds: pendingIds,
        allowResumeFromReplay:
          cfg.resumeSessions &&
          !!options.sessionId &&
          (options.purpose === undefined ||
            options.purpose === 'compaction' ||
            isEphemeral),
        dshSessionId: options.sessionId,
        purpose: options.purpose,
        invalidatedAcpSessionIds: this.#invalidatedAcpSessionIds,
      });
      const syncPlan =
        this.#divergedInFlightSessionId && rawSyncPlan.kind !== 'resolve-pending-tools'
          ? (() => {
              const divergedSid = this.#divergedInFlightSessionId;
              this.#divergedInFlightSessionId = undefined;
              this.#invalidateAcpSession(divergedSid, 'agy_checkpoint_diverged');
              return { kind: 'cold-full-replay' as const, reason: 'acp-session-invalidated' };
            })()
          : rawSyncPlan;

      const priorWarmSessionId = this.#activeAcpSessionId;
      if (syncPlan.kind !== 'resolve-pending-tools') {
        const replace = syncPlan.kind !== 'warm-incremental';
        await this.#abortInFlightTurn(replace);
        if (replace || !this.#activeAcpSessionId) {
          this.#endpoint?.dispose();
          this.#endpoint = undefined;
        }
      }
      let endpoint = await this.#ensureEndpoint(cfg);
      endpoint.setTools(options.tools);
      let resumed = false;
      const reloadSessionId =
        syncPlan.kind === 'resume-incremental'
          ? syncPlan.resumeAcpSessionId
          : syncPlan.kind === 'warm-incremental' && !this.#activeAcpSessionId
            ? priorWarmSessionId
            : undefined;
      let resumedAfterClosingToolTail = false;
      if (reloadSessionId && client.capabilities?.loadSession) {
        try {
          const resumeDbPath = resolveAgyConversationDbPath(reloadSessionId);
          if (fs.existsSync(resumeDbPath)) {
            await waitForSqliteWalClear(resumeDbPath);
            const repair = repairAgyConversationDbTail({
              dbPath: resumeDbPath,
              sessionId: reloadSessionId,
            });
            resumedAfterClosingToolTail = repair.appendedClosingStep;
            if (repair.repaired && repair.remainingSteps === 0) {
              throw new Error('Repaired session has zero remaining steps');
            }
          }
          const loadT0 = Date.now();
          await client.loadSession({ sessionId: reloadSessionId, endpoint, cwd: cfg.workingDirectory });
          sessionOpMs += Date.now() - loadT0;
          if (sessionOpMs >= SLOW_SESSION_START_MS) {
            this.#logger?.warn?.(
              '[%s] slow_session_start: session/load took %dms (sid=%s)',
              this.id,
              sessionOpMs,
              reloadSessionId,
            );
          }
          this.#activeAcpSessionId = reloadSessionId;
          this.#activeRawModelId = undefined;
          resumed = true;
        } catch {
          // Even a timed-out load may have received the URL. Revoke it before trajectory rebuild.
          endpoint.dispose();
          this.#endpoint = undefined;
          endpoint = await this.#ensureEndpoint(cfg);
          endpoint.setTools(options.tools);
        }
      }
      const queue = new AsyncEventQueue<TurnQueueEvent>();
      let detachBatch = endpoint.onNextBatch((calls) => {
        queue.push({ kind: 'tool-batch', calls });
      });

      const callbacks: AcpStreamCallbacks = {
        onThoughtDelta: (text) => queue.push({ kind: 'thought', text }),
        onTextDelta: (text) => queue.push({ kind: 'text', text }),
        onUsageUpdate: (used, size) => {
          this.#catalog.recordContextWindow(targetRawModelId, size);
          if (used > 0 && this.#inFlightTurnUsage) {
            this.#inFlightTurnUsage.pendingStepUsed = used;
            this.#inFlightTurnUsage.lastStepUsed = used;
            this.#inFlightTurnUsage.authoritativeLastStepUsed = used;
            this.#inFlightTurnUsage.finalStepObservedUsed = used;
          }
        },
      };

      const onAbort = () => {
        const reason =
          options.signal?.reason instanceof Error
            ? options.signal.reason
            : new Error(String(options.signal?.reason ?? 'Request aborted'));
        if (this.#activeAcpSessionId) {
          client.cancelPrompt(this.#activeAcpSessionId);
        }
        endpoint.cancelAllPending(reason.message);
        queue.push({ kind: 'aborted', reason });
      };
      options.signal?.addEventListener('abort', onAbort, { once: true });

      let delivered = false;
      let createdFreshSessionId: string | undefined;
      try {
        if (syncPlan.kind === 'resolve-pending-tools' && this.#inFlightPrompt) {
          if (!this.#activeRawModelId) throw new Error('Missing active model for pending prompt');
          targetRawModelId = this.#activeRawModelId;
          client.setStreamCallbacks(this.#activeAcpSessionId!, callbacks);
          this.#attachPromptCompletion(this.#inFlightPrompt, queue);
          let resolvedChars = 0;
          for (const res of syncPlan.resolutions) {
            const content = await buildMcpToolResultContent({
              content: res.content,
              trailingNotes: res.trailingNotes,
              loadImage: this.#loadImage,
              signal: options.signal,
            });
            for (const item of content) {
              resolvedChars += item.type === 'text' ? item.text.length : 1024;
            }
            endpoint.resolveToolCall(res.toolCallId, {
              content,
              isError: res.isError,
            });
          }
          if (this.#inFlightTurnUsage) {
            this.#inFlightTurnUsage.pendingInputDeltaTokens = Math.max(
              1,
              Math.ceil(resolvedChars / 4),
            );
          }
        } else {
          const routingBridgeToolNames =
            options.purpose !== undefined && !endpoint.hasTools
              ? undefined
              : endpoint.bridgeToolNames;

          let latestAnchorMeta: AgyReplayMetadata | undefined;
          for (let i = options.messages.length - 1; i >= 0; i--) {
            const candidate = extractReplayMetadata(options.messages[i]!);
            if (candidate) {
              latestAnchorMeta = candidate;
              break;
            }
          }
          const restoreBaselineFromAnchor = (acpSessionId: string) => {
            if (
              this.#cachedPromptBaseline === 0 &&
              latestAnchorMeta?.acpSessionId === acpSessionId &&
              typeof latestAnchorMeta.cachedPromptBaseline === 'number' &&
              latestAnchorMeta.cachedPromptBaseline > 0 &&
              typeof latestAnchorMeta.baselineUpdatedAt === 'number' &&
              now - latestAnchorMeta.baselineUpdatedAt <= IMPLICIT_CACHE_TTL_MS
            ) {
              this.#cachedPromptBaseline = latestAnchorMeta.cachedPromptBaseline;
            }
          };

          let promptParts: AcpPromptPart[] | undefined;
          const incremental = this.#activeAcpSessionId && (
            syncPlan.kind === 'warm-incremental' || (syncPlan.kind === 'resume-incremental' && resumed)
          );
          let fresh: AcpNewSessionResult | undefined;
          if (!incremental) {
            const openT0 = Date.now();
            fresh = await this.#openFreshSession(client, endpoint, cfg);
            createdFreshSessionId = fresh.sessionId;
            const openMs = Date.now() - openT0;
            sessionOpMs += openMs;
            if (openMs >= SLOW_SESSION_START_MS) {
              this.#logger?.warn?.(
                '[%s] slow_session_start: session/new took %dms (sid=%s)',
                this.id,
                openMs,
                fresh.sessionId,
              );
            }
          }
          targetRawModelId = await this.#selectModel(client, options, cfg, fresh);
          if (incremental) {
            restoreBaselineFromAnchor(this.#activeAcpSessionId!);
            preTurnBaseline = this.#cachedPromptBaseline;
            let effectiveTail = syncPlan.tailMessages;
            if (
              syncPlan.kind === 'resume-incremental' &&
              syncPlan.anchorHadToolCalls &&
              resumedAfterClosingToolTail
            ) {
              let firstNonTool = 0;
              while (firstNonTool < effectiveTail.length && effectiveTail[firstNonTool]!.role === 'tool') {
                firstNonTool++;
              }
              effectiveTail = effectiveTail.slice(firstNonTool);
            }
            promptParts = await buildIncrementalPromptParts({
              tailMessages: effectiveTail,
              priorSystemPrompt: syncPlan.priorSystemPrompt,
              loadImage: this.#loadImage,
              signal: options.signal,
              nativeAudioModel: isNativeAudioAgyModel(options.model),
            });
            if (resumed && options.purpose !== 'compaction' && !isEphemeral) {
              const routing = formatHarnessGuidelines(undefined, routingBridgeToolNames ?? false);
              if (routing) promptParts.unshift({ type: 'text', text: routing });
            }
          } else {
            const split = splitMessagesForTrajectorySync(options.messages);
            const convertedSteps = split.hasPriorTurns
              ? convertDshMessagesToAgySteps({
                  historyMessages: split.historyMessages,
                  explicitSystem: options.system,
                  tools: options.tools,
                  bridgeToolNames: routingBridgeToolNames ?? false,
                })
              : [];

            if (convertedSteps.length > 0) {
              if (!client.capabilities?.loadSession || !this.#activeAcpSessionId) {
                throw new Error(
                  'Cannot rebuild multi-turn history: agy ACP session/load capability is unavailable.',
                );
              }
              const freshSessionId = this.#activeAcpSessionId;
              const dbPath = resolveAgyConversationDbPath(freshSessionId);
              if (!fs.existsSync(dbPath)) {
                throw new Error(
                  `Cannot rebuild multi-turn history: expected agy SQLite trajectory database at ${dbPath}.`,
                );
              }
              let loadedFreshSession = false;
              try {
                await client.closeSession(freshSessionId);
                this.#clearActiveSessionState();
                await waitForSqliteWalClear(dbPath);
                hydrateAgyConversationDb({
                  dbPath,
                  sessionId: freshSessionId,
                  steps: convertedSteps,
                });
                await client.loadSession({
                  sessionId: freshSessionId,
                  endpoint,
                  cwd: cfg.workingDirectory,
                });
                loadedFreshSession = true;
                await client.setModel(freshSessionId, targetRawModelId);
                this.#activeAcpSessionId = freshSessionId;
                this.#activeRawModelId = targetRawModelId;

                const priorSystemPrompt = extractSystemPrompt(
                  options.messages,
                  options.system,
                  split.historyMessages.length,
                );
                promptParts = await buildIncrementalPromptParts({
                  tailMessages: split.tailMessages,
                  priorSystemPrompt,
                  loadImage: this.#loadImage,
                  signal: options.signal,
                  nativeAudioModel: isNativeAudioAgyModel(options.model),
                });
                if (options.purpose !== 'compaction') {
                  const routing = formatHarnessGuidelines(
                    undefined,
                    routingBridgeToolNames ?? false,
                  );
                  if (routing) promptParts.unshift({ type: 'text', text: routing });
                }
              } catch (sqliteErr) {
                if (loadedFreshSession && !this.#activeAcpSessionId) {
                  await client.closeSession(freshSessionId).catch(() => {});
                }
                await this.#cleanupDisposableDb(freshSessionId, 'failed_sqlite_rebuild');
                if (options.signal?.aborted) {
                  throw options.signal.reason ?? sqliteErr;
                }
                const errMsg = sqliteErr instanceof Error ? sqliteErr.message : String(sqliteErr);
                const fallback = await buildLosslessProtocolReplayParts({
                  historyMessages: split.historyMessages,
                  tailMessages: split.tailMessages,
                  explicitSystem: options.system,
                  bridgeToolNames: routingBridgeToolNames ?? false,
                  loadImage: this.#loadImage,
                  signal: options.signal,
                  nativeAudioModel: isNativeAudioAgyModel(options.model),
                });
                if (fallback.totalTextBytes > MAX_LOSSLESS_PROTOCOL_REPLAY_BYTES) {
                  this.#logger?.warn?.(
                    '[%s] sqlite_rebuild_failed_too_large: %s (%d bytes > %d)',
                    this.id,
                    errMsg,
                    fallback.totalTextBytes,
                    MAX_LOSSLESS_PROTOCOL_REPLAY_BYTES,
                  );
                  throw new Error(
                    `Cannot rebuild multi-turn history: SQLite trajectory rebuild failed (${errMsg}) and serialized history (${fallback.totalTextBytes} bytes) exceeds lossless ACP limit (${MAX_LOSSLESS_PROTOCOL_REPLAY_BYTES} bytes).`,
                  );
                }
                this.#logger?.warn?.(
                  '[%s] sqlite_rebuild_fallback: falling back to lossless ACP replay (%d bytes) after error: %s',
                  this.id,
                  fallback.totalTextBytes,
                  errMsg,
                );
                if (this.#activeAcpSessionId) {
                  const staleSid = this.#activeAcpSessionId;
                  this.#clearActiveSessionState();
                  await client.closeSession(staleSid).catch(() => {});
                }
                endpoint.dispose();
                this.#endpoint = undefined;
                endpoint = await this.#ensureEndpoint(cfg);
                endpoint.setTools(options.tools);
                detachBatch();
                detachBatch = endpoint.onNextBatch((calls) => {
                  queue.push({ kind: 'tool-batch', calls });
                });
                const fallbackFresh = await this.#openFreshSession(client, endpoint, cfg);
                createdFreshSessionId = fallbackFresh.sessionId;
                targetRawModelId = await this.#selectModel(client, options, cfg, fallbackFresh);
                promptParts = fallback.parts;
              }
            } else {
              promptParts = await buildInitialTurnPromptParts({
                messages: options.messages,
                systemPrompt,
                bridgeToolNames: routingBridgeToolNames,
                loadImage: this.#loadImage,
                signal: options.signal,
                nativeAudioModel: isNativeAudioAgyModel(options.model),
              });
            }
          }

          const turnUsage = createInFlightTurnUsageState();
          turnUsage.estimatedPrevTotalTokens = this.#cachedPromptBaseline;
          turnUsage.pendingInputDeltaTokens = estimatePromptPartsTokens(promptParts);
          this.#inFlightTurnUsage = turnUsage;
          if (options.signal?.aborted) throw options.signal.reason;
          client.setStreamCallbacks(this.#activeAcpSessionId!, callbacks);
          const promptPromise = client.prompt(
            this.#activeAcpSessionId!,
            promptParts,
            cfg.requestTimeoutMs > 0 ? cfg.requestTimeoutMs : undefined,
          );
          this.#trackInFlightPrompt(client, promptPromise);
          this.#attachPromptCompletion(promptPromise, queue);
        }

        // Stream events out as DSH StreamChunks
        let nextBlockIndex = 0;
        let stepOutputChars = 0;
        let stepThoughtChars = 0;
        let hasVisibleText = false;
        let pendingLeadingWhitespace = '';
        let emptyOutputRetries = 0;
        let accumulatedRetryOutputTokens = 0;
        let accumulatedRetryReasoningTokens = 0;
        let lastEmptyAttemptUsage: TokenUsage | undefined;
        let openBlock:
          | { index: number; type: 'reasoning' | 'text'; text: string }
          | undefined;

        const closeOpenBlock = (): StreamChunk | undefined => {
          if (!openBlock) return undefined;
          const chunk: StreamChunk = {
            type: 'block-end',
            index: openBlock.index,
            block:
              openBlock.type === 'reasoning'
                ? { type: 'reasoning', text: openBlock.text }
                : { type: 'text', text: openBlock.text },
          };
          openBlock = undefined;
          return chunk;
        };

        const buildReplayEnvelope = () => {
          const historyPrefixDigest = computeHistoryPrefixDigest(
            options.messages,
            options.messages.length,
            options.system,
          );
          const meta: AgyReplayMetadata = {
            version: 1,
            dshSessionId: options.sessionId,
            acpSessionId: this.#activeAcpSessionId ?? '',
            rawModelId: targetRawModelId,
            syncedMessageCount: options.messages.length + 1,
            toolsFingerprint: toolsFp,
            historyPrefixDigest,
            ...(this.#cachedPromptBaseline > 0
              ? {
                  cachedPromptBaseline: this.#cachedPromptBaseline,
                  baselineUpdatedAt: Date.now(),
                }
              : {}),
          };
          if (!isEphemeral) {
            this.#lastToolsFingerprint = toolsFp;
            this.#lastHistoryPrefixDigest = historyPrefixDigest;
          }
          return { response: meta };
        };

        while (true) {
          const step = await queue.next();
          if (step.done) break;
          const ev = step.value;

          if (ev.kind === 'thought') {
            if (!hasVisibleText) pendingLeadingWhitespace = '';
            if (openBlock && openBlock.type !== 'reasoning') {
              yield closeOpenBlock()!;
            }
            if (!openBlock) {
              openBlock = { index: nextBlockIndex++, type: 'reasoning', text: '' };
              yield { type: 'block-start', index: openBlock.index, blockType: 'reasoning' };
            }
            openBlock.text += ev.text;
            stepOutputChars += ev.text.length;
            stepThoughtChars += ev.text.length;
            yield { type: 'reasoning-delta', index: openBlock.index, text: ev.text };
            continue;
          }

          if (ev.kind === 'text') {
            if (!hasVisibleText) {
              if (ev.text.trim().length === 0) {
                pendingLeadingWhitespace += ev.text;
                continue;
              }
              hasVisibleText = true;
            }
            const textChunk =
              pendingLeadingWhitespace.length > 0
                ? pendingLeadingWhitespace + ev.text
                : ev.text;
            pendingLeadingWhitespace = '';
            if (openBlock && openBlock.type !== 'text') {
              yield closeOpenBlock()!;
            }
            if (!openBlock) {
              openBlock = { index: nextBlockIndex++, type: 'text', text: '' };
              yield { type: 'block-start', index: openBlock.index, blockType: 'text' };
            }
            openBlock.text += textChunk;
            stepOutputChars += textChunk.length;
            yield { type: 'text-delta', index: openBlock.index, text: textChunk };
            continue;
          }

          if (ev.kind === 'tool-batch') {
            pendingLeadingWhitespace = '';
            const closed = closeOpenBlock();
            if (closed) yield closed;

            for (const call of ev.calls) {
              const idx = nextBlockIndex++;
              const callId = ToolCallId(call.toolCallId);
              stepOutputChars += call.toolName.length + call.argumentsJson.length;
              yield { type: 'block-start', index: idx, blockType: 'tool-call' };
              yield {
                type: 'tool-call-delta',
                index: idx,
                id: callId,
                name: call.toolName,
                argumentsDelta: call.argumentsJson,
              };
              yield {
                type: 'block-end',
                index: idx,
                block: {
                  type: 'tool-call',
                  id: callId,
                  name: call.toolName,
                  arguments: call.argumentsJson,
                },
              };
            }

            const turnUsage = this.#inFlightTurnUsage;
            if (turnUsage) {
              turnUsage.toolBatchCount += 1;
              const estOutTokens = Math.max(1, Math.ceil(stepOutputChars / 4));
              const fallbackStepUsed =
                (turnUsage.estimatedPrevTotalTokens ?? this.#cachedPromptBaseline) +
                (turnUsage.pendingInputDeltaTokens ?? 1) +
                estOutTokens;
              const hasAuthoritativeUsed =
                turnUsage.pendingStepUsed !== undefined && turnUsage.pendingStepUsed > 0;
              const stepUsed = hasAuthoritativeUsed
                ? turnUsage.pendingStepUsed!
                : fallbackStepUsed;
              turnUsage.pendingStepUsed = undefined;
              turnUsage.finalStepObservedUsed = undefined;
              turnUsage.pendingInputDeltaTokens = 0;

              if (stepUsed > 0) {
                const { usage: stepUsage, nextCachedPromptBaseline, compacted } =
                  estimateIntermediateStepUsage({
                    stepUsedTokens: stepUsed,
                    emittedOutputChars: stepOutputChars,
                    emittedThoughtChars: stepThoughtChars,
                    cachedPromptBaseline: this.#cachedPromptBaseline,
                    authoritative: hasAuthoritativeUsed,
                  });
                if (compacted) {
                  turnUsage.compactionDetected = true;
                  if (options.purpose === undefined) {
                    agyCheckpointDiverged = true;
                    this.#divergedInFlightSessionId = this.#activeAcpSessionId;
                  }
                }
                this.#cachedPromptBaseline = nextCachedPromptBaseline;
                const stepPromptTokens =
                  stepUsage.inputTokens +
                  (stepUsage.cacheReadTokens ?? 0) +
                  (stepUsage.cacheWriteTokens ?? 0);
                const visibleOutTokens = Math.max(
                  0,
                  stepUsage.outputTokens - (stepUsage.reasoningTokens ?? 0),
                );
                // Reasoning (`thought`) tokens are not re-injected verbatim as raw prompt text
                // on subsequent steps; exclude them so fallback steps never drift upward.
                turnUsage.estimatedPrevTotalTokens = stepPromptTokens + visibleOutTokens;
                turnUsage.lastStepUsed = stepUsed;
                turnUsage.emittedInput += stepUsage.inputTokens;
                turnUsage.emittedOutput += stepUsage.outputTokens;
                turnUsage.emittedCacheRead += stepUsage.cacheReadTokens ?? 0;
                turnUsage.emittedCacheWrite += stepUsage.cacheWriteTokens ?? 0;
                turnUsage.emittedReasoning += stepUsage.reasoningTokens ?? 0;
                turnUsage.emittedSteps += 1;
                if (!hasAuthoritativeUsed) {
                  turnUsage.heuristicEmittedSteps += 1;
                }
                yield { type: 'usage', usage: stepUsage };
              }
            }

            delivered = true;
            yield {
              type: 'finish',
              reason: { kind: 'tool-calls' },
              replayState: buildReplayEnvelope(),
            };
            queue.close();
            break;
          }

          if (ev.kind === 'prompt-done') {
            const turnUsage = this.#inFlightTurnUsage;
            this.#inFlightTurnUsage = undefined;
            this.#inFlightPrompt = undefined;
            const closed = closeOpenBlock();
            if (closed) yield closed;

            const { usage, nextCachedPromptBaseline } = reconcileFinalStepUsage(
              ev.response.usage,
              turnUsage,
            );
            if (usage) {
              this.#cachedPromptBaseline = nextCachedPromptBaseline;
            }
            if (
              options.purpose === undefined &&
              (Boolean(turnUsage?.compactionDetected) ||
                (syncPlan.kind !== 'cold-full-replay' &&
                  preTurnBaseline >= 16_000 &&
                  nextCachedPromptBaseline > 0 &&
                  nextCachedPromptBaseline < Math.floor(preTurnBaseline * 0.7)))
            ) {
              agyCheckpointDiverged = true;
            }

            // Upstream Gemini occasionally concludes a heavy multi-step tool loop with reasoning
            // followed only by "\n" or "" (`stopReason: 'end_turn'`). `agy`'s built-in empty-output
            // check only catches zero-length strings, letting "\n" slip through and swallowing the
            // user-visible reply. Automatically nudge the exact same warm ACP session to emit the
            // actual final answer before closing the turn.
            const canContinueEmptyOutput =
              !hasVisibleText &&
              ev.response.stopReason !== 'max_tokens' &&
              ev.response.stopReason !== 'cancelled' &&
              emptyOutputRetries < MAX_EMPTY_OUTPUT_RETRIES &&
              !options.signal?.aborted &&
              Boolean(this.#activeAcpSessionId) &&
              client.alive;

            if (canContinueEmptyOutput) {
              pendingLeadingWhitespace = '';
              if (usage) {
                accumulatedRetryOutputTokens += usage.outputTokens;
                accumulatedRetryReasoningTokens += usage.reasoningTokens ?? 0;
                lastEmptyAttemptUsage = usage;
              }
              emptyOutputRetries += 1;
              stepOutputChars = 0;
              stepThoughtChars = 0;

              const continuationParts: AcpPromptPart[] = [
                {
                  type: 'text',
                  text: 'Your previous response contained no visible text output (empty or whitespace only). Provide your complete response directly now without repeating completed tool calls.',
                },
              ];
              const retryTurnUsage = createInFlightTurnUsageState();
              retryTurnUsage.estimatedPrevTotalTokens = this.#cachedPromptBaseline;
              retryTurnUsage.pendingInputDeltaTokens = estimatePromptPartsTokens(continuationParts);
              this.#inFlightTurnUsage = retryTurnUsage;

              const retryPromise = client.prompt(
                this.#activeAcpSessionId!,
                continuationParts,
                cfg.requestTimeoutMs > 0 ? cfg.requestTimeoutMs : undefined,
              );
              this.#trackInFlightPrompt(client, retryPromise);
              this.#attachPromptCompletion(retryPromise, queue);
              continue;
            }

            pendingLeadingWhitespace = '';
            const finalUsage = mergeContinuationUsage(
              usage,
              accumulatedRetryOutputTokens,
              accumulatedRetryReasoningTokens,
              lastEmptyAttemptUsage,
            );
            if (finalUsage) {
              yield { type: 'usage', usage: finalUsage };
            }
            const promptTotal = finalUsage
              ? finalUsage.inputTokens +
                (finalUsage.cacheReadTokens ?? 0) +
                (finalUsage.cacheWriteTokens ?? 0)
              : 0;
            const cacheHitRatio =
              finalUsage && promptTotal > 0
                ? Math.round(((finalUsage.cacheReadTokens ?? 0) / promptTotal) * 100) / 100
                : 0;
            this.#logger?.debug?.(
              '[%s] turn complete sync=%s model=%s sid=%s sessionOpMs=%d totalMs=%d prompt=%d cacheHit=%s',
              this.id,
              syncPlan.kind,
              targetRawModelId,
              this.#activeAcpSessionId ?? '-',
              sessionOpMs,
              Date.now() - turnStartedAt,
              promptTotal,
              cacheHitRatio,
            );

            const stopReason =
              ev.response.stopReason === 'max_tokens'
                ? ({ kind: 'max-tokens' } as const)
                : ({ kind: 'stop' } as const);

            delivered = true;
            yield {
              type: 'finish',
              reason: stopReason,
              replayState: buildReplayEnvelope(),
            };
            queue.close();
            break;
          }

          if (ev.kind === 'aborted') {
            this.#inFlightTurnUsage = undefined;
            // Preserve #inFlightPrompt so finally -> #abortInFlightTurn() awaits the cancelled
            // session/prompt flush before closing the session and releasing SQLite locks.
            queue.close();
            throw ev.reason;
          }

          if (ev.kind === 'error') {
            this.#inFlightTurnUsage = undefined;
            this.#inFlightPrompt = undefined;
            queue.close();
            throw ev.error;
          }
        }
      } finally {
        options.signal?.removeEventListener('abort', onAbort);
        detachBatch();
        queue.close();
        if (this.#activeAcpSessionId) client.setStreamCallbacks(this.#activeAcpSessionId);
        const activeSidAtExit = this.#activeAcpSessionId;
        const shouldInvalidateDiverged =
          agyCheckpointDiverged && (!this.hasPendingToolTurn || !delivered);
        let disposableCleanupReason: string | undefined;
        if (options.purpose === 'compaction') {
          this.#invalidateAcpSession(activeSidAtExit, 'compaction_session_consumed');
          this.#divergedInFlightSessionId = undefined;
          disposableCleanupReason = 'compaction_session_consumed';
        } else if (shouldInvalidateDiverged) {
          this.#invalidateAcpSession(activeSidAtExit, 'agy_checkpoint_diverged');
          this.#divergedInFlightSessionId = undefined;
          disposableCleanupReason = 'agy_checkpoint_diverged';
        } else if (
          isEphemeral &&
          (syncPlan.kind === 'cold-full-replay' || this.hasPendingToolTurn) &&
          createdFreshSessionId &&
          createdFreshSessionId === activeSidAtExit
        ) {
          disposableCleanupReason = 'ephemeral_fresh_session';
        }
        if (
          !delivered ||
          options.purpose === 'compaction' ||
          shouldInvalidateDiverged ||
          (isEphemeral && (syncPlan.kind === 'cold-full-replay' || this.hasPendingToolTurn))
        ) {
          endpoint.dispose();
          this.#endpoint = undefined;
          await this.#abortInFlightTurn(true);
          if (disposableCleanupReason && activeSidAtExit) {
            await this.#cleanupDisposableDb(activeSidAtExit, disposableCleanupReason);
          }
        }
      }
    } catch (err) {
      if (leasedClient && isTransportRecycleError(err, options.signal)) {
        this.#logger?.warn?.(
          '[%s] transport_recycled: detaching unhealthy ACP transport after error: %s',
          this.id,
          err instanceof Error ? err.message : String(err),
        );
        await this.#transport.taintAndDetach(leasedClient);
      }
      throw err;
    } finally {
      if (releaseTurnLease) {
        await releaseTurnLease();
      }
      this.#busy = false;
      this.#lastUsedAt = Date.now();
      this.#scheduleIdleTimer(cfg.idleTtlMs);
    }
  }

  async dispose(): Promise<void> {
    this.#clearIdleTimer();
    this.#endpoint?.dispose();
    this.#endpoint = undefined;
    this.#inFlightTurnUsage = undefined;
    this.#inFlightPrompt = undefined;
    const promptLease = this.#inFlightPromptLease;
    this.#inFlightPromptLease = undefined;
    const sessionId = this.#activeAcpSessionId;
    const ownedDisposableSid = this.#ownedDisposableSessionId;
    this.#clearActiveSessionState();
    this.#ownedDisposableSessionId = undefined;
    this.#invalidatedAcpSessionIds.clear();
    this.#divergedInFlightSessionId = undefined;
    const client = this.#client;
    this.#client = undefined;
    if (sessionId) await client?.closeSession(sessionId);
    if (promptLease) await promptLease();
    if (this.#disposableSlot && sessionId && sessionId === ownedDisposableSid) {
      await this.#cleanupDisposableDb(sessionId, 'disposable_slot_closed');
    }
    if (this.#ownsTransport) await this.#transport.dispose();
  }

  #trackInFlightPrompt(client: AcpWorkerClient, promptPromise: Promise<AcpPromptResponse>): void {
    const prevLease = this.#inFlightPromptLease;
    this.#inFlightPrompt = promptPromise;
    const nextLease = this.#transport.acquireLease(client);
    this.#inFlightPromptLease = nextLease;
    if (prevLease) void prevLease();
    const onSettled = () => {
      if (this.#inFlightPrompt === promptPromise) {
        this.#inFlightPrompt = undefined;
      }
      if (this.#inFlightPromptLease === nextLease) {
        this.#inFlightPromptLease = undefined;
      }
      void nextLease();
    };
    promptPromise.then(onSettled, onSettled);
  }

  async #ensureClient(cfg: ResolvedAgyAcpConfig): Promise<AcpWorkerClient> {
    if (this.hasPendingToolTurn && this.#client?.alive) {
      return this.#client;
    }
    const client = await this.#transport.get(cfg);
    if (client !== this.#client) {
      this.#endpoint?.dispose();
      this.#endpoint = undefined;
      this.#clearActiveSessionState();
      this.#inFlightPrompt = undefined;
      const oldLease = this.#inFlightPromptLease;
      this.#inFlightPromptLease = undefined;
      if (oldLease) await oldLease();
      this.#inFlightTurnUsage = undefined;
      this.#client = client;
    }
    return client;
  }

  async #ensureEndpoint(cfg: ResolvedAgyAcpConfig): Promise<McpSessionEndpoint> {
    if (this.#endpoint) return this.#endpoint;
    this.#endpoint = await this.#mcpBridge.createSessionEndpoint({
      maxToolOutputBytes: cfg.maxToolOutputBytes,
      batchWindowMs: cfg.batchWindowMs,
      onCallDisconnected: (info) => {
        this.#logger?.warn?.(
          '[%s] mcp_tool_call_disconnected: tool=%s callId=%s after %dms (will rebuild trajectory when tool finishes)',
          this.id,
          info.toolName,
          info.toolCallId,
          info.pendingMs,
        );
      },
    });
    return this.#endpoint;
  }

  async #openFreshSession(
    client: AcpWorkerClient,
    endpoint: McpSessionEndpoint,
    cfg: ResolvedAgyAcpConfig,
  ): Promise<AcpNewSessionResult> {
    if (this.#activeAcpSessionId) {
      await client.closeSession(this.#activeAcpSessionId);
      this.#clearActiveSessionState();
    }

    const created = await client.createSession({
      endpoint,
      cwd: cfg.workingDirectory,
    });

    this.#activeAcpSessionId = created.sessionId;
    if (this.#disposableSlot) {
      this.#ownedDisposableSessionId = created.sessionId;
    }
    this.#activeRawModelId = created.currentModelId;
    return created;
  }

  async #ensureCatalog(client: AcpWorkerClient, cfg: ResolvedAgyAcpConfig): Promise<void> {
    if (this.#catalog.snapshot?.rawModels.length) return;
    const probe = await client.createSession({ cwd: cfg.workingDirectory });
    try {
      if (probe.availableModels.length) this.#catalog.update(probe.availableModels, probe.tier);
    } finally {
      await client.closeSession(probe.sessionId);
      await this.#cleanupDisposableDb(probe.sessionId, 'catalog_probe');
    }
  }

  async #selectModel(
    client: AcpWorkerClient,
    options: Pick<GenerateOptions<string>, 'model' | 'reasoningEffort'>,
    cfg: ResolvedAgyAcpConfig,
    fresh?: AcpNewSessionResult,
  ): Promise<string> {
    const sessionId = this.#activeAcpSessionId;
    if (!sessionId) throw new Error('Cannot select a model without an active ACP session');
    // Fresh data overrides the shared cache, even if empty. Never probe twice.
    if (fresh) this.#catalog.update(fresh.availableModels, fresh.tier);
    else await this.#ensureCatalog(client, cfg);
    const snapshot = this.#catalog.snapshot;
    if (!snapshot?.rawModels.length) {
      throw new Error('dsh-agy-native: agy returned an empty model catalog; cannot verify the requested model.');
    }
    const targetRawModelId = this.#catalog.resolveRawModelId(options.model, options.reasoningEffort);
    if (!snapshot.rawModels.some((m) => m.modelId === targetRawModelId)) {
      throw new Error(
        `dsh-agy-native: model '${targetRawModelId}' is not available on this Google subscription (${snapshot.tier?.name ?? 'unknown tier'}). Available: ${snapshot.rawModels.map((m) => m.modelId).join(', ')}`,
      );
    }
    if (this.#activeRawModelId !== targetRawModelId) {
      await client.setModel(sessionId, targetRawModelId);
    }
    this.#activeRawModelId = targetRawModelId;
    return targetRawModelId;
  }

  async #abortInFlightTurn(closeExistingSession: boolean): Promise<void> {
    let settledInTime = true;
    const inFlight = this.#inFlightPrompt;
    if (inFlight && this.#activeAcpSessionId && this.#client?.alive) {
      settledInTime = false;
      // Signal session/cancel BEFORE rejecting suspended MCP calls so `agy` exits with
      // `stopReason: 'cancelled'` instead of triggering an extra LLM retry round-trip.
      this.#client.cancelPrompt(this.#activeAcpSessionId);
      this.#endpoint?.cancelAllPending('Turn superseded');
      await Promise.race([
        inFlight.then(
          () => {
            settledInTime = true;
          },
          () => {
            settledInTime = true;
          },
        ),
        new Promise<void>((r) => {
          const timer = setTimeout(r, 5_000);
          timer.unref?.();
        }),
      ]);
    } else {
      this.#endpoint?.cancelAllPending('Turn superseded');
    }
    this.#inFlightTurnUsage = undefined;
    this.#inFlightPrompt = undefined;
    const promptLease = this.#inFlightPromptLease;
    this.#inFlightPromptLease = undefined;
    if (closeExistingSession || !settledInTime) {
      if (this.#activeAcpSessionId && this.#client?.alive) {
        await this.#client.closeSession(this.#activeAcpSessionId);
      }
      this.#clearActiveSessionState();
    }
    if (promptLease) {
      await promptLease();
    }
  }

  #clearActiveSessionState(): void {
    this.#activeAcpSessionId = undefined;
    this.#activeRawModelId = undefined;
    this.#lastToolsFingerprint = undefined;
    this.#lastHistoryPrefixDigest = undefined;
    this.#cachedPromptBaseline = 0;
  }

  #attachPromptCompletion(
    promptPromise: Promise<AcpPromptResponse>,
    queue: AsyncEventQueue<TurnQueueEvent>,
  ): void {
    promptPromise.then(
      (response) => {
        queue.push({ kind: 'prompt-done', response });
      },
      (err: unknown) => {
        const error = err instanceof Error ? err : new Error(String(err));
        queue.push({ kind: 'error', error });
      },
    );
  }

  #scheduleIdleTimer(idleTtlMs: number): void {
    this.#clearIdleTimer();
    if (idleTtlMs <= 0) return;
    this.#idleTimer = setTimeout(() => {
      if (!this.#busy && !this.hasPendingToolTurn) {
        this.#onIdle?.();
        void this.dispose();
      } else {
        this.#scheduleIdleTimer(idleTtlMs);
      }
    }, idleTtlMs);
    this.#idleTimer.unref?.();
  }

  #clearIdleTimer(): void {
    if (this.#idleTimer) {
      clearTimeout(this.#idleTimer);
      this.#idleTimer = undefined;
    }
  }
}

interface AgyPoolOptions {
  getConfig: () => ResolvedAgyAcpConfig;
  mcpBridge: LoopbackMcpBridge;
  catalog: AgyModelCatalog;
  loadImage?: ImageBytesLoader;
  logger?: AgyAdapterLogger;
}

/** Multiplex independent DSH conversations over one long-lived ACP connection. */
export class AgyWorkerPool {
  readonly #sessions = new Map<string | symbol, SessionRuntime>();
  #transport = new SharedTransport();
  readonly #locks = new Map<SessionRuntime, Promise<void>>();
  readonly #opts: AgyPoolOptions;
  #probe?: Promise<void>;

  constructor(opts: AgyPoolOptions) {
    this.#opts = opts;
  }

  async ensureCatalogLoaded(): Promise<void> {
    if (this.#opts.catalog.snapshot?.rawModels.length) return;
    return this.#probe ??= this.#probeCatalog().finally(() => { this.#probe = undefined; });
  }

  async #probeCatalog(): Promise<void> {
    const probe = new SessionRuntime({
      ...this.#opts,
      transport: this.#transport,
      disposable: true,
      id: 'catalog',
    });
    try {
      await probe.probeCatalog();
    } finally {
      await probe.dispose();
    }
  }

  async *stream(options: GenerateOptions<string>): AsyncGenerator<StreamChunk> {
    if (options.signal?.aborted) throw options.signal.reason;
    const existingSlot = options.sessionId
      ? this.#sessions.get(String(options.sessionId))
      : undefined;
    const usesConversationSession =
      Boolean(options.sessionId) &&
      (options.purpose === undefined ||
        options.purpose === 'compaction' ||
        (options.purpose === 'ephemeral' &&
          !existingSlot?.hasPendingToolTurn &&
          !(existingSlot && this.#locks.has(existingSlot))));
    let key: string | symbol = usesConversationSession
      ? String(options.sessionId)
      : Symbol('request');
    // Unkeyed tool continuations can rejoin only another unkeyed request.
    if (typeof key === 'symbol' && options.purpose === undefined) {
      for (let i = options.messages.length - 1; i >= 0; i--) {
        const replay = extractReplayMetadata(options.messages[i]!);
        if (!replay) continue;
        for (const [candidate, runtime] of this.#sessions) {
          if (typeof candidate === 'symbol' && runtime.activeAcpSessionId === replay.acpSessionId) key = candidate;
        }
        break;
      }
    }
    let slot = this.#sessions.get(key);
    if (!slot) {
      slot = new SessionRuntime({
        ...this.#opts,
        transport: this.#transport,
        disposable: typeof key === 'symbol',
        id: String(key),
        onIdle: () => { this.#sessions.delete(key); },
      });
      this.#sessions.set(key, slot);
    }
    const previous = this.#locks.get(slot);
    let release!: () => void;
    const lock = new Promise<void>(resolve => { release = resolve; });
    this.#locks.set(slot, lock);
    await previous;
    try {
      yield* slot.streamTurn(options);
    } finally {
      release();
      if (this.#locks.get(slot) === lock) {
        this.#locks.delete(slot);
        if (typeof key === 'symbol' && !slot.hasPendingToolTurn) {
          this.#sessions.delete(key);
          await slot.dispose();
        }
      }
    }
  }

  async dispose(): Promise<void> {
    await Promise.allSettled([...this.#sessions.values()].map(slot => slot.dispose()));
    this.#sessions.clear();
    await this.#transport.dispose();
    // The host can restart this adapter instance after disposal. Reopen lazily on first use.
    this.#transport = new SharedTransport();
  }
}

// Preserve the public constructor exported by ./core.
export { SessionRuntime as AgyWorkerSlot };
