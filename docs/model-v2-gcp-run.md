# Runbook: Train Model v2 on a Compute Engine T4

This runbook carries out the training run that `docs/model-v2-compute.md` fixes, on one on-demand Compute Engine VM with one NVIDIA T4, as its amendment of 2026-12-16 decides. Each step says why it exists, gives the commands, a read-only check, and how to undo it. An operator runs each step from the repository root on their own machine, or on the VM where the step says so, and reads its output before the next.

> **Note:** As of 2026-12-16 these resources exist and are not created here: the network `hr-train` with subnet `hr-train-us-central1` (10.10.0.0/24) and the firewall rule `hr-train-allow-iap-ssh` (tcp:22 from 35.235.240.0/20 only, target tag `hr-train`); the service account `hr-train-vm`, which holds `roles/storage.objectViewer` on the bucket and no project role; and the bucket `gs://hr-train-3c1f9af0` (us-central1, uniform access, public access prevention enforced). The pair run was uploaded to `gs://hr-train-3c1f9af0/pairs/` on 2026-12-17 UTC: `run.json`, `files.sha256` and four tars whose SHA-256s are in `scripts/vm/pairs_v2_2_tars.sha256`.

> **Note:** Steps 1 to 7 were run on 2026-12-17, and steps 3 and 5 are written here as they ran: the first version bundled `origin/main`, which a check clone showed to be empty, and gave the service user the home `/opt/hr`, which `gcloud` on the VM refused. Steps 6 and 7 ran as written, and what they showed is recorded under each. Step 8's two commands ran from the operator's machine during the real run. Step 10.1 ran on 2026-12-23 and is written here as it ran. The commands of step 9 and of steps 10.2 and 10.3 follow `gcloud` 560.0.0's help text, not a run; a step whose command is refused is fixed here before the next step.

## How the run works

The VM runs `dataset/run_parts.py` as the systemd service `hr-train.service`, which starts at boot. The runner trains `synthetic` and then `mixed`, part by part: a fresh arm starts in `data/training_runs/v2_<arm>_<tag>`, and every later start resumes from the newest `epoch_NNNN.pt` into the next `_rN` directory. A VM restart, for example after host maintenance, is a new part. Divergence (train.py exits 3), any other failure, or two newest parts that saved no checkpoint stop the run with the marker `runner_<tag>.stopped`; a finished run leaves `runner_<tag>.done`. While either marker exists, the runner starts nothing.

When the runner ends with done or stopped, `scripts/vm/after_run.sh` copies the run's files to the bucket and powers the VM off. Every 10 minutes `scripts/vm/upload.sh` copies each finished checkpoint to `gs://hr-train-3c1f9af0/runs/`, once. Every 15 minutes `scripts/vm/watchdog.py` checks for progress, and the VM powers off after 3 hours without any (`STALL_SECONDS` in `/etc/hr-train.env`). The VM is also created with a 10-day run-time limit that stops it, counted from its latest start. Stopping keeps the disk, so a stopped run loses at most the epoch in progress.

## 0. Before starting

Every `gcloud` command passes `--project`. On the machine this was written on, gcloud's default project is a different, older project, and bucket commands work there too because bucket names are global, so a missing flag can go unnoticed.

```bash
PROJECT=project-71485526-287c-41c7-bbc
ZONE=us-central1-c
BUCKET=hr-train-3c1f9af0
SA="hr-train-vm@${PROJECT}.iam.gserviceaccount.com"
VM=hr-train-run
```

## 1. Let the VM write run files, under runs/ only

Why: the VM's account can only read the bucket. The run's checkpoints have to leave the VM so that a lost disk or an accidental delete does not lose them. `roles/storage.objectCreator` lets the account create objects without reading, replacing or deleting any (its own description says it does not give permission to "view, delete, or replace objects"); the condition limits it to names under `runs/`.

```bash
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --project "$PROJECT" \
  --member "serviceAccount:$SA" --role roles/storage.objectCreator \
  --condition "expression=resource.name.startsWith('projects/_/buckets/$BUCKET/objects/runs/'),title=runs-only" \
  > /dev/null
```

Check: `gcloud storage buckets get-iam-policy "gs://$BUCKET" --project "$PROJECT"` lists the binding with its condition. Once the policy holds a conditional binding, every later `add-iam-policy-binding` or `remove-iam-policy-binding` on this bucket needs `--condition` (`--condition=None` for an unconditional one). Step 6 tests that a file outside `runs/`, and a second copy of an existing object, are refused.

Undo: the same command with `remove-iam-policy-binding` and the same member, role and condition.

## 2. Close the default network's rules open to the internet

Why: the project's `default` network allows SSH, RDP and ICMP from 0.0.0.0/0. This run never uses it, but a VM created without naming a network lands there.

```bash
gcloud compute firewall-rules delete default-allow-ssh default-allow-rdp default-allow-icmp \
  --project "$PROJECT" --quiet
```

Check: `gcloud compute firewall-rules list --project "$PROJECT" --format "value(name,network,sourceRanges.list())"` shows no rule with 0.0.0.0/0.

Undo: `gcloud compute firewall-rules create default-allow-ssh --project "$PROJECT" --network default --allow tcp:22 --source-ranges 0.0.0.0/0`, and the same for `default-allow-rdp` (tcp:3389) and `default-allow-icmp` (icmp).

## 3. Upload the code as a git bundle at a merged commit

Why: `dataset/train.py` records the git head, and the VM should run exactly the commit that was reviewed. A bundle carries the history; its SHA-256 is checked on the VM before it is cloned. The bundle is made from the branch `main`, brought level with `origin/main` (the fetch refuses if the two have diverged): `git clone` reads only branches and tags from a bundle, so a bundle of `origin/main` clones as an empty repository.

```bash
git fetch origin main:main
COMMIT="$(git rev-parse main)"
mkdir -p data/gcp_upload
git bundle create "data/gcp_upload/hr-$COMMIT.bundle" main
BUNDLE_SHA256="$(shasum -a 256 "data/gcp_upload/hr-$COMMIT.bundle" | cut -d' ' -f1)"
gcloud storage cp --no-clobber "data/gcp_upload/hr-$COMMIT.bundle" "gs://$BUCKET/code/" --project "$PROJECT"
echo "$COMMIT $BUNDLE_SHA256"
```

Check: `git bundle list-heads "data/gcp_upload/hr-$COMMIT.bundle"` prints `$COMMIT refs/heads/main`, and `gcloud storage ls -l "gs://$BUCKET/code/" --project "$PROJECT"` lists the bundle. Keep `COMMIT` and `BUNDLE_SHA256` for step 5.

## 4. Create the VM

Why: the settings of the timing run of 2026-12-15, with a disk large enough for the pairs (43 GB), the environment and the checkpoints, the 10-day limit (about 2.8 times the 3.6-day projection; it restarts with every start), the `hr-train` network, OS Login, and the project's SSH keys blocked. `--deletion-protection` makes a delete fail until it is turned off in step 10.

```bash
gcloud compute instances create "$VM" --project "$PROJECT" --zone "$ZONE" \
  --machine-type n1-standard-8 --accelerator count=1,type=nvidia-tesla-t4 \
  --maintenance-policy TERMINATE --restart-on-failure --provisioning-model STANDARD \
  --max-run-duration 10d --instance-termination-action STOP \
  --image-family common-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release \
  --boot-disk-size 200GB --boot-disk-type pd-balanced \
  --network hr-train --subnet hr-train-us-central1 --tags hr-train \
  --service-account "$SA" --scopes storage-rw \
  --metadata enable-oslogin=TRUE,block-project-ssh-keys=TRUE,serial-port-enable=FALSE \
  --shielded-vtpm --shielded-integrity-monitoring --no-shielded-secure-boot \
  --deletion-protection
```

If the zone has no T4 available, use another zone in us-central1 (on 2026-12-15, -a and -b had none and -c did); the subnet covers the whole region.

Check: `gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$ZONE" --format "value(status,scheduling.onHostMaintenance,scheduling.automaticRestart,scheduling.maxRunDuration.seconds)"` prints RUNNING, TERMINATE, True and 864000.

The VM gets an external address: setup reaches Ubuntu's repositories, GitHub, PyPI and the PyTorch index, and the network has no Cloud NAT. Inbound traffic is refused except SSH from IAP's range, the network's one ingress rule.

Costs while it exists: the T4 and the machine while running (about $0.73 per hour, see `docs/model-v2-compute.md`), and the 200 GB disk while it exists, running or not (about $0.66 a day).

## 5. Set the VM up (on the VM)

Connect through IAP: `gcloud compute ssh "$VM" --project "$PROJECT" --zone "$ZONE" --tunnel-through-iap`. On the VM, with `COMMIT` and `BUNDLE_SHA256` from step 3 and the run's tag and epochs (step 6 uses the drill's):

```bash
sudo useradd --system --create-home --home-dir /home/hrtrain --shell /usr/sbin/nologin hrtrain
sudo install -d -o hrtrain -g hrtrain -m 0750 /opt/hr
sudo runuser -u hrtrain -- bash -c "cd /opt/hr \
  && gcloud storage cp gs://hr-train-3c1f9af0/code/hr-$COMMIT.bundle . \
  && echo '$BUNDLE_SHA256  hr-$COMMIT.bundle' | sha256sum -c - \
  && git clone --quiet --no-checkout hr-$COMMIT.bundle repo \
  && git -C repo bundle verify ../hr-$COMMIT.bundle \
  && git -C repo checkout --quiet --detach $COMMIT"
sudo bash /opt/hr/repo/scripts/vm/setup.sh project-71485526-287c-41c7-bbc hr-train-3c1f9af0 drill 2
```

The service user's home is under `/home` because `gcloud` on this image is the `google-cloud-cli` snap, and snap refuses to run for a user whose home is elsewhere ("home directories outside of /home needs configuration"). `/opt/hr` holds the repository and uv.

`setup.sh` installs packages, uv, the locked environment and the CUDA torch build, checks the GPU from torch, fetches and checks the pairs, and installs the units without starting them. It stops at the first failed step.

Check: the last line reads `setup done`, and `systemctl is-enabled hr-train.service hr-upload.timer hr-watchdog.timer` prints `enabled` three times.

## 6. The drill (on the VM, then from the operator's machine)

Why: the restart, the upload, the write-once copies and the power-off have only run with stand-ins. The drill runs them on this VM with the real data: 2 epochs per arm under the tag `drill`, so its parts (`v2_<arm>_drill`) can never be taken for the real run's. It takes about 2 hours 20 minutes: three starts of `verify` over 43 GB (the first part, the part after the restart and the first `mixed` part) and four epochs.

1. Start: `sudo systemctl start hr-train.service hr-upload.timer hr-watchdog.timer`. Follow with `journalctl -u hr-train -f` and `tail -f /opt/hr/repo/data/training_runs/v2_synthetic_drill.log`. Record epoch 1's seconds from `history.jsonl`; it is the first full-epoch measurement on the T4 (the go or no-go figure of the plan: more than about twice the projected 25.6 minutes means stop and plan again).
2. Write-once, after the first upload pass has copied `epoch_0001.pt`: as `hrtrain`, `echo x | gcloud storage cp - gs://hr-train-3c1f9af0/runs/v2_synthetic_drill/epoch_0001.pt` and `echo x | gcloud storage cp - gs://hr-train-3c1f9af0/outside.txt` must both be refused.
3. Restart: during synthetic epoch 2, `sudo reboot`. After the VM is back, the service must have started `v2_synthetic_drill_r1`, resumed from `epoch_0001.pt`, with no `runner_drill.stopped`.
4. End: after mixed epoch 2 the VM powers itself off. From the operator's machine: the instance status is TERMINATED, and `gcloud storage ls -r "gs://$BUCKET/runs/" --project "$PROJECT"` lists every drill part's checkpoints, `history.jsonl`, logs and `runner_drill.done`.

> **Note:** The drill of 2026-12-17 ran from 09:47:00 to 12:07:22 UTC, 2 hours 20 minutes, and passed all four checks. Epoch 1 took 1,640 seconds (27.3 minutes). From each part's start to its `Verified 350884 files` line took 4 minutes 47 seconds, 7 minutes 25 seconds and 7 minutes 18 seconds, read from the three part logs. Both writes of check 2 were refused, and the object's generation was unchanged. After the reboot of check 3, `v2_synthetic_drill_r1` started at 10:30:10 from `epoch_0001.pt`, with no `runner_drill.stopped`. In check 4 the status was TERMINATED by 12:09, and the listing held 19 objects.

## 7. Start the real run

Start the VM (`gcloud compute instances start "$VM" --project "$PROJECT" --zone "$ZONE"`). At boot the service finds `runner_drill.done`, starts nothing and leaves the VM up. On the VM:

```bash
sudo sed -i 's/^TAG=.*/TAG=2/; s/^EPOCHS=.*/EPOCHS=100/' /etc/hr-train.env
sudo systemctl start hr-train.service
```

The parts are then `v2_synthetic_2`, `v2_mixed_2` and their `_rN`, as `docs/model-v2-compute.md` names them.

> **Note:** On 2026-12-17 the VM was started at 12:10 UTC. The runner logged `Run drill is held by runner_drill.done; nothing was started` and exited 11, and `after_run.sh` left the VM up. `systemctl is-system-running` then printed `degraded`, and `systemctl --failed` listed `hr-train.service` (that exit) and `nvidia-fabricmanager.service`. The second was not looked into; at 12:19 the T4 showed 98% utilization under the run. `v2_synthetic_2` started at 12:10:57 UTC.

## 8. Watch it (from the operator's machine)

```bash
gcloud compute instances describe "$VM" --project "$PROJECT" --zone "$ZONE" --format "value(status)"
for arm in synthetic mixed; do
  gcloud storage ls "gs://$BUCKET/runs/v2_${arm}_2*/epoch_*.pt" --project "$PROJECT" | sort | tail -1
done
```

The newest `epoch_NNNN.pt` of each arm shows progress without connecting to the VM. `history.jsonl`, `best.pt`, `final.pt` and the part logs are copied only by the final pass (`scripts/vm/upload.sh`), so until the run ends the bucket holds no per-epoch figures.

## 9. If the VM stopped before the run finished

A stop by the watchdog, the 10-day limit or a host maintenance event the VM was not restarted from keeps the disk. Start the VM; with no marker present the service resumes from the newest checkpoint. With `runner_2.stopped` present it starts nothing: read the marker and the part's log, fix the cause, then remove the marker and start the service.

## 10. When the run is done

1. Copy the run to the operator's machine: `gcloud storage cp -r --no-clobber "gs://$BUCKET/runs/v2_synthetic_2" "gs://$BUCKET/runs/v2_mixed_2" "gs://$BUCKET/runs/v2_synthetic_2.log" "gs://$BUCKET/runs/v2_mixed_2.log" "gs://$BUCKET/runs/runner_2.done" data/training_runs/ --project "$PROJECT"`. Then list the same objects with `gcloud storage objects list "gs://$BUCKET/runs/v2_synthetic_2/**" "gs://$BUCKET/runs/v2_mixed_2/**" "gs://$BUCKET/runs/v2_synthetic_2.log" "gs://$BUCKET/runs/v2_mixed_2.log" "gs://$BUCKET/runs/runner_2.done" --format=json --project "$PROJECT"` and compare each object's `size` and base64 `md5_hash` with the size and MD5 of its local copy.

   > **Note:** On 2026-12-23 this copied 211 objects, 3,682,551,871 bytes, and every object matched its local copy by size and MD5. The same comparison, run on a copy of one file with one byte appended, reported a mismatch. MD5 is compared rather than CRC32C because Python's standard library computes MD5 and has no CRC32C.
2. Delete the VM and its disk (needs approval): `gcloud compute instances update "$VM" --project "$PROJECT" --zone "$ZONE" --no-deletion-protection`, then `gcloud compute instances delete "$VM" --project "$PROJECT" --zone "$ZONE"`.
3. Deleting the bucket, the service account, the firewall rule, the subnet and the network is a separate decision.
