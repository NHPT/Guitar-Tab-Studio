"""One infrastructure recovery: same frozen experiment, no disk feature cache."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path
import shutil
import traceback

from .download_guitar_techs_polyphonic import digests, project_path, write_json
from .pitch_completion_v2_inputs import DEFAULT_RUN, verify_commitment


def main():
    run = project_path(DEFAULT_RUN)
    with (run / "trainer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit_path = run / "reports/storage-runtime-amendment.json"
        if audit_path.exists():
            raise SystemExit("The one storage recovery has already been performed")
        old = json.loads((run / "status.json").read_text())
        if old["state"] != "failed" or old.get("failure_reason") != "Diagnostic features would violate the free-space reserve":
            raise SystemExit("Recovery only applies to the recorded disk-cache interruption")
        events = [json.loads(line) for line in (run / "reports/training.jsonl").read_text().splitlines() if line]
        if any(e["stage"] == "cpu-diagnostic-evaluation" for e in events):
            raise SystemExit("This recovery requires no prior diagnostic quality measurement")
        commitment, recipe, _, _, sampling = verify_commitment(run)
        write_json(run / "reports/pre-storage-recovery-status.json", old)
        write_json(run / "reports/pre-storage-recovery-failure.json", json.loads((run / "reports/failure.json").read_text()))
        allowed_ids = set(sampling["diagnostic"])
        removed = 0
        directory = project_path(run / "diagnostic-features")
        # Only reproducible task-generated diagnostic arrays are removed.
        for path in directory.glob("*.npy"):
            path = project_path(path)
            if not path.stem.isdigit() or int(path.stem) not in allowed_ids:
                raise ValueError("Unexpected file in the diagnostic cache")
            removed += path.stat().st_size
            path.unlink()
        audit = {
            "kind": "pitch-completion-v2-storage-only-runtime-amendment",
            "input_commitment_sha256": digests(run / "commitment.json")["sha256"],
            "recipe_sha256": commitment["recipe_sha256"],
            "recovery_implementation_sha256": digests(Path(__file__))["sha256"],
            "reason": old["failure_reason"], "derived_feature_bytes_removed": removed,
            "diagnostic_disk_cache_enabled": False,
            "in_memory_cache_mib_unchanged": recipe["resources"]["feature_cache_mib"],
            "feature_values_dtype_and_transform_unchanged": True,
            "architecture_seed_sampling_losses_decoder_epochs_unchanged": True,
            "last_confirmed_optimizer_step": old["optimizer_steps"],
            "quality_metrics_observed_before_recovery": False,
            "partial_unsaved_optimizer_state_reconstructed_by_deterministic_prefix_replay": True,
            "unlogged_partial_updates_may_have_been_lost": True,
            "free_mib_after_cache_removal": shutil.disk_usage(run).free / 1024**2,
            "P2_audio_opened": False,
        }
        write_json(audit_path, audit)
        from .train_pitch_completion_v2 import Trainer
        trainer = Trainer(run)
        # This disables only optional reads/writes of derived NPY arrays. The
        # original feature transform, float16 rounding, masks and memory cap stay.
        trainer.dataset.diagnostic = set()
        emit = trainer.log.event
        confirmed = False

        def recorded_event(stage, **values):
            nonlocal confirmed
            if stage == "cpu-diagnostic" and values.get("epoch") == 1 and values.get("optimizer_steps") == old["optimizer_steps"]:
                observed = values.get("loss")
                if observed is None or abs(observed - old["loss"]) > 1e-7:
                    raise RuntimeError("Replayed CPU prefix differs from the interrupted experiment")
                confirmed = True
                audit["deterministic_prefix_replay_verified"] = True
                audit["replayed_loss"] = observed
                write_json(audit_path, audit)
            if stage == "cpu-diagnostic-evaluation" and not confirmed:
                raise RuntimeError("Quality evaluation cannot precede recovery-prefix verification")
            emit(stage, **values)

        trainer.log.event = recorded_event
        trainer.log.event("storage-recovery", state="running", optimizer_steps=0,
                          disk_feature_cache_enabled=False, previous_confirmed_steps=old["optimizer_steps"])
        try:
            trainer.run_all()
        except Exception as error:
            trainer.log.event("failed", state="failed", error_type=type(error).__name__, failure_reason=str(error))
            traceback.print_exc()
            raise SystemExit(1)


if __name__ == "__main__":
    main()
