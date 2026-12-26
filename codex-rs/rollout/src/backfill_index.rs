//! Indexes rollouts into SQLite while other Codex processes may be changing them.
//!
//! Live writers append to a rollout before they update SQLite. Every write here therefore checks,
//! while holding SQLite's writer lock, that each rollout is still the version that was read. A
//! rollout that changed is read again instead of being written from the older copy. An append that
//! lands after the check belongs to a writer whose own SQLite update must wait for this commit, and
//! [`RolloutIndexer::settle`] rereads the rollout before the backfill completes.

use std::collections::HashMap;
use std::ffi::OsString;
use std::path::Path;
use std::path::PathBuf;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use codex_state::BackfillRow;
use codex_state::BackfillStats;
use codex_state::DB_ERROR_METRIC;
use codex_state::StateRuntime;
use codex_state::ThreadMetadata;
use futures::StreamExt;
use tokio::sync::Semaphore;
use tracing::warn;

use crate::compression;
use crate::metadata::BACKFILL_BATCH_SIZE;
use crate::metadata::BackfillRolloutPath;
use crate::metadata::discover_rollouts;
use crate::metadata::extract_metadata_from_rollout;
use crate::metadata::thread_id_from_rollout_path;
use crate::state_db::normalize_cwd_for_state_db;

const READ_CONCURRENCY: usize = 8;
/// Rollouts held in memory at once. A rollout at or over the budget is read alone.
const READ_BUDGET_MIB: u32 = 64;
/// Reads of a rollout that keeps changing before its row is only created, never replaced.
const MAX_READS: usize = 3;
const MAX_SETTLE_PASSES: usize = 3;

/// Identifies the bytes that were read. A same-size rewrite that also restores the modification
/// time is not detected; Codex only appends to rollouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RolloutVersion {
    len: u64,
    modified: SystemTime,
}

impl RolloutVersion {
    /// `fs::metadata` opens the file on Windows, so appends through an open handle are visible.
    fn of(path: &Path) -> Option<Self> {
        let metadata = std::fs::metadata(path).ok()?;
        Some(Self {
            len: metadata.len(),
            modified: metadata.modified().ok()?,
        })
    }

    fn modified_millis(self) -> i64 {
        self.modified
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|since| i64::try_from(since.as_millis()).ok())
            .unwrap_or_default()
    }

    /// Share of the read budget, allowing for decompression.
    fn read_weight(self, path: &Path) -> u32 {
        let expansion = if path.extension().is_some_and(|extension| extension == "zst") {
            10
        } else {
            1
        };
        u32::try_from(self.len.saturating_mul(expansion).div_ceil(1 << 20))
            .unwrap_or(u32::MAX)
            .clamp(1, READ_BUDGET_MIB)
    }
}

enum ReadRollout {
    Ready {
        version: RolloutVersion,
        row: Box<BackfillRow>,
        parse_errors: usize,
        /// The rollout kept changing, so this copy may create a missing row but not replace one.
        create_only: bool,
    },
    Unreadable {
        version: RolloutVersion,
        error: anyhow::Error,
    },
    /// Moved, compressed or deleted since discovery. Settling finds it under its new path.
    Gone,
}

pub(crate) struct RolloutIndexer<'a> {
    runtime: &'a StateRuntime,
    codex_home: &'a Path,
    default_provider: &'a str,
    /// Version of every rollout this run has dealt with, readable or not.
    seen: HashMap<PathBuf, RolloutVersion>,
    pub(crate) stats: BackfillStats,
}

impl<'a> RolloutIndexer<'a> {
    pub(crate) fn new(
        runtime: &'a StateRuntime,
        codex_home: &'a Path,
        default_provider: &'a str,
    ) -> Self {
        Self {
            runtime,
            codex_home,
            default_provider,
            seen: HashMap::new(),
            stats: BackfillStats {
                scanned: 0,
                upserted: 0,
                failed: 0,
            },
        }
    }

    /// Index one batch and advance the checkpoint to its last rollout, normally in one commit.
    /// Returns whether the checkpoint is known to be durable.
    pub(crate) async fn index_batch(&mut self, batch: &[BackfillRolloutPath]) -> bool {
        let Some(last) = batch.last() else {
            return false;
        };
        self.stats.scanned = self.stats.scanned.saturating_add(batch.len());
        let Err(err) = self.write(batch, Some(&last.watermark)).await else {
            return true;
        };
        // One bad row, or a commit whose outcome is unknown. Writes are repeatable either way.
        warn!("failed to index a rollout batch, indexing its rollouts one by one: {err}");
        self.write_separately(batch).await;
        match self.runtime.checkpoint_backfill(&last.watermark).await {
            Ok(()) => true,
            Err(err) => {
                warn!(
                    "failed to checkpoint backfill at {}: {err}",
                    self.codex_home.display()
                );
                false
            }
        }
    }

    /// Before completion, index rollouts that have no usable row or changed after they were read.
    /// This covers moves into paths the checkpoint has passed and appends during a commit.
    pub(crate) async fn settle(&mut self) {
        for _ in 0..MAX_SETTLE_PASSES {
            let rows = match self.runtime.thread_rollout_selections().await {
                Ok(rows) => rows,
                Err(err) => {
                    warn!("failed to check indexed rollouts: {err}");
                    return;
                }
            };
            let mut rollouts = discover_rollouts(self.codex_home).await;
            rollouts.retain(|rollout| {
                let row = thread_id_from_rollout_path(&rollout.path)
                    .and_then(|thread_id| rows.get(&thread_id.to_string()));
                self.needs_indexing(&rollout.path, row)
            });
            if rollouts.is_empty() {
                return;
            }
            for batch in rollouts.chunks(BACKFILL_BATCH_SIZE) {
                if let Err(err) = self.write(batch, /*watermark*/ None).await {
                    warn!("failed to settle a rollout batch: {err}");
                    self.write_separately(batch).await;
                }
            }
        }
    }

    fn needs_indexing(&self, path: &Path, row: Option<&(PathBuf, i64)>) -> bool {
        let Some(version) = RolloutVersion::of(path) else {
            return false;
        };
        let seen = self.seen.get(path);
        if seen == Some(&version) {
            return false;
        }
        match row {
            None => true,
            Some((selected, updated_at_ms)) if plain_name(selected) == plain_name(path) => {
                seen.is_some()
                    || version.modified_millis() > *updated_at_ms
                    || !rollout_exists(selected)
            }
            Some((selected, _)) => !rollout_exists(selected),
        }
    }

    async fn write_separately(&mut self, rollouts: &[BackfillRolloutPath]) {
        for rollout in rollouts {
            if let Err(err) = self
                .write(std::slice::from_ref(rollout), /*watermark*/ None)
                .await
            {
                self.stats.failed = self.stats.failed.saturating_add(1);
                warn!("failed to index rollout {}: {err}", rollout.path.display());
            }
        }
    }

    /// Write the current version of each rollout, and the checkpoint if given, in one commit.
    async fn write(
        &mut self,
        rollouts: &[BackfillRolloutPath],
        watermark: Option<&str>,
    ) -> anyhow::Result<()> {
        let mut slots: Vec<ReadRollout> = rollouts.iter().map(|_| ReadRollout::Gone).collect();
        let mut pending: Vec<usize> = (0..rollouts.len()).collect();
        let mut reads = 0;
        loop {
            reads += 1;
            for (index, read) in self.read(rollouts, &pending).await {
                slots[index] = read;
            }
            let (sources, rows): (Vec<_>, Vec<_>) = slots
                .iter()
                .enumerate()
                .filter_map(|(index, slot)| match slot {
                    ReadRollout::Ready {
                        version,
                        row,
                        create_only,
                        ..
                    } => Some(((index, *version, *create_only), row.as_ref())),
                    ReadRollout::Unreadable { .. } | ReadRollout::Gone => None,
                })
                .unzip();
            let is_current = |row: usize| {
                let (index, version, create_only) = sources[row];
                let found = RolloutVersion::of(&rollouts[index].path);
                let current = found == Some(version) || (create_only && found.is_some());
                #[cfg(test)]
                test_hook::reached(test_hook::Stage::Locked, &rollouts[index].path);
                current
            };
            let may_replace = |row: usize, existing: &ThreadMetadata| {
                let (index, _, create_only) = sources[row];
                !create_only && may_select(&rollouts[index].path, &existing.rollout_path)
            };
            let changed = self
                .runtime
                .write_backfill_rows(&rows, watermark, is_current, may_replace)
                .await?;
            if changed.is_empty() {
                break;
            }
            let changed: Vec<usize> = changed.into_iter().map(|row| sources[row].0).collect();
            pending.clear();
            for index in changed {
                if RolloutVersion::of(&rollouts[index].path).is_none() {
                    slots[index] = ReadRollout::Gone;
                } else if reads < MAX_READS {
                    pending.push(index);
                } else if let ReadRollout::Ready { create_only, .. } = &mut slots[index] {
                    *create_only = true;
                }
            }
        }
        for (rollout, slot) in rollouts.iter().zip(slots) {
            self.record(rollout, slot);
            #[cfg(test)]
            test_hook::reached(test_hook::Stage::Committed, &rollout.path);
        }
        Ok(())
    }

    /// Read rollouts a few at a time, in order, without holding any SQLite lock.
    async fn read(
        &self,
        rollouts: &[BackfillRolloutPath],
        indexes: &[usize],
    ) -> Vec<(usize, ReadRollout)> {
        let budget = &Semaphore::new(READ_BUDGET_MIB as usize);
        futures::stream::iter(indexes.iter().copied())
            .map(|index| async move {
                let rollout = &rollouts[index];
                // Taken before the read, so a change during the read is a mismatch later.
                let Some(version) = RolloutVersion::of(&rollout.path) else {
                    return (index, ReadRollout::Gone);
                };
                let _permit = budget
                    .acquire_many(version.read_weight(&rollout.path))
                    .await
                    .ok();
                let read = self.read_rollout(rollout, version).await;
                #[cfg(test)]
                test_hook::reached(test_hook::Stage::Read, &rollout.path);
                (index, read)
            })
            .buffered(READ_CONCURRENCY)
            .collect()
            .await
    }

    async fn read_rollout(
        &self,
        rollout: &BackfillRolloutPath,
        version: RolloutVersion,
    ) -> ReadRollout {
        match extract_metadata_from_rollout(&rollout.path, self.default_provider).await {
            Ok(outcome) => {
                let mut metadata = outcome.metadata;
                metadata.cwd = normalize_cwd_for_state_db(&metadata.cwd);
                if rollout.archived {
                    // Extraction sets `updated_at` to the rollout's modification time.
                    metadata.archived_at.get_or_insert(metadata.updated_at);
                }
                ReadRollout::Ready {
                    version,
                    row: Box::new(BackfillRow {
                        metadata,
                        memory_mode: outcome.memory_mode.unwrap_or_else(|| "enabled".to_string()),
                    }),
                    parse_errors: outcome.parse_errors,
                    create_only: false,
                }
            }
            Err(_) if RolloutVersion::of(&rollout.path).is_none() => ReadRollout::Gone,
            Err(error) => ReadRollout::Unreadable { version, error },
        }
    }

    fn record(&mut self, rollout: &BackfillRolloutPath, slot: ReadRollout) {
        let version = match slot {
            ReadRollout::Ready {
                version,
                parse_errors,
                ..
            } => {
                if parse_errors > 0
                    && let Some(metric_client) = codex_otel::global()
                {
                    let _ = metric_client.counter(
                        DB_ERROR_METRIC,
                        parse_errors as i64,
                        &[("stage", "backfill_sessions")],
                    );
                }
                self.stats.upserted = self.stats.upserted.saturating_add(1);
                version
            }
            ReadRollout::Unreadable { version, error } => {
                self.stats.failed = self.stats.failed.saturating_add(1);
                warn!(
                    "failed to extract rollout {}: {error}",
                    rollout.path.display()
                );
                version
            }
            ReadRollout::Gone => return,
        };
        self.seen.insert(rollout.path.clone(), version);
    }
}

/// Reverting a thread selects a new rollout whose name sorts after the old one. Never move a row
/// back to an older rollout while the one it selects still exists.
fn may_select(path: &Path, selected: &Path) -> bool {
    plain_name(selected) <= plain_name(path) || !rollout_exists(selected)
}

fn plain_name(path: &Path) -> Option<OsString> {
    compression::plain_rollout_path(path)
        .file_name()
        .map(OsString::from)
}

/// Whether a rollout exists in either its plain or compressed form.
fn rollout_exists(path: &Path) -> bool {
    let plain = compression::plain_rollout_path(path);
    let mut compressed = plain.clone().into_os_string();
    compressed.push(".zst");
    plain.exists() || Path::new(&compressed).exists()
}

/// Lets a unit test change files at exact points. Not compiled outside this crate's tests.
#[cfg(test)]
pub(crate) mod test_hook {
    use std::cell::RefCell;
    use std::path::Path;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Stage {
        /// Read, and no lock is held.
        Read,
        /// Checked under the writer lock, and not yet committed.
        Locked,
        Committed,
    }

    type Hook = Box<dyn FnMut(Stage, &Path)>;

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub(crate) fn set(hook: impl FnMut(Stage, &Path) + 'static) {
        HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    }

    pub(crate) fn reached(stage: Stage, path: &Path) {
        HOOK.with(|slot| {
            if let Some(hook) = slot.borrow_mut().as_mut() {
                hook(stage, path);
            }
        });
    }
}

#[cfg(test)]
#[path = "backfill_index_tests.rs"]
mod tests;
