# Running the Regime SPO+ sweep on EC2

Each backtest takes about 1 CPU-minute. There are two sweeps, each run as a `--stage` of `run_sweep.py` with its axes in [configs.py](configs.py):

| Stage | Axes | Backtests | 8-core laptop | 16-core `c7a.4xlarge` |
|---|---|---|---|---|
| `coarse` | `COARSE_AXES` | 2,160 | 6–8 h | 2–4 h (about $4) |
| `targeted` | `TARGETED_AXES` | 625 | 1.5–2 h | 40–60 min (under $1) |

Costs are on-demand in us-east-1, so check the current price. The targeted sweep is short enough to run on a laptop too, with the same command.

[model-training-vpc.yaml](model-training-vpc.yaml) creates the network and the instance. On first boot, the instance clones this repo from GitHub and installs the requirements, so **push your code first**.

## Before you start
- Use the **us-east-1** region, as the AMI ID in the template only exists there.
- Check that your *Running On-Demand Standard instances* quota (in Service Quotas) has 16 vCPUs free. Other running Standard instances count towards it.
- Set an AWS Budget alert (e.g. $20).

## Steps
Run the commands from the repo root on your laptop (PowerShell), unless a step says otherwise.

1. In CloudFormation, create a stack from `model-training-vpc.yaml` and fill in:
   - `SshCidr`: your public IP followed by `/32` (see https://checkip.amazonaws.com).
   - `SubnetAvailabilityZone`: any zone that offers the instance type. Try another one if the launch fails.
   - `IsNewKeyPair`: `false` only if the `regime-spo` key pair already exists.

2. Download the private key. `PrivateKeyParameterName` and `InstancePublicIp` are in the stack's Outputs tab. Note that the `InstancePublicIp` refers to the EC2 instance's Public IPv4 address. If `IsNewKeyPair` is `false`, skip the download and point `$key` to your existing key file.
   ```powershell
   $key = "$HOME\.ssh\regime-spo.pem"
   $ip = "<InstancePublicIp>"
   aws ssm get-parameter --name <PrivateKeyParameterName> --with-decryption --query Parameter.Value --output text --region us-east-1 | Out-File -Encoding ascii $key
   ```

3. Wait for the first-boot install to finish. It should report `status: done`; if not, check `/var/log/user-data.log` on the instance.
   ```powershell
   ssh -i $key ec2-user@$ip "cloud-init status --wait"
   ```
   There should be a prompt to ask if you want to continue connecting (yes/no/[fingerprint]). If you are unable to type anything, then press `Ctrl+C` to exit the prompt and paste this instead:
   ```powershell
   ssh -o StrictHostKeyChecking=accept-new -i $key ec2-user@$ip
   ```

4. Copy the data (ensure your powershell is in the repo directory), which is gitignored and therefore not on GitHub:
   ```powershell
   scp -i $key data/processed/fred_md.pkl data/processed/fred_md_tcodes.pkl data/processed/fama_french_five_factor.csv "ec2-user@${ip}:spo/data/processed/"
   scp -i $key data/raw/etf_prices_train.csv "ec2-user@${ip}:spo/data/raw/"
   ```

5. Connect to the instance, then start a tmux session so the sweep keeps running after you disconnect:
   ```powershell
   ssh -i $key ec2-user@$ip
   ```
   ```bash
   tmux new -s sweep
   cd ~/spo && source .venv/bin/activate
   ```

6. On the instance, check the setup with 4 permutations, then run the sweep you want:
   ```bash
   python regime_spo_ec2_script/run_sweep.py --stage smoke
   python regime_spo_ec2_script/run_sweep.py --stage coarse 2>&1 | tee sweep.log
   python regime_spo_ec2_script/run_sweep.py --stage targeted 2>&1 | tee targeted_sweep.log
   ```
   The targeted sweep saves to `models/sweeps/targeted`. For the steps below, replace `coarse` with `targeted`, `2160` with `625` and `sweep.log` with `targeted_sweep.log`.
   Detach with `Ctrl-b d` and reattach with `tmux attach -t sweep`. See [Monitoring progress](#monitoring-progress).

7. Once the sweep prints `done`, leave the instance and copy the results back to your laptop.
   - If you are scrolling in tmux, press `q`.
   - Type `exit` to close tmux, then `exit` again to disconnect. The prompt now starts with `PS`. `$key` and `$ip` are still set in that window. They only need setting again if you open a new one.
   - Pack the results into one file before copying, as copying thousands of small files one at a time takes far longer. Extracting overwrites local files with the same name, and adds the stage folders it holds (e.g. `targeted`) next to the ones you already have.
   ```powershell
   mkdir -Force models #create the folder if missing, keeping its contents
   ssh -i $key ec2-user@$ip "tar -czf sweeps.tar.gz -C spo/models sweeps" #on the instance, pack the sweeps folder into one file
   scp -i $key "ec2-user@${ip}:sweeps.tar.gz" models/ #download the packed file
   tar -xzf models/sweeps.tar.gz -C models #unpack into models/sweeps, replacing files with the same name
   scp -i $key "ec2-user@${ip}:spo/sweep.log" models/ #download the log
   ```
   Check that the copy is complete. Both commands should print the same number, which is below 2,160 if any permutations failed:
   ```powershell
   (Get-ChildItem models/sweeps/coarse/spo -Filter *.pkl).Count #count the result files on your laptop
   ssh -i $key ec2-user@$ip "ls spo/models/sweeps/coarse/spo/*.pkl | wc -l" #count the result files on the instance
   ```

8. **Stop the instance and delete the stack** once the results are on your laptop. This removes the instance and its disk, so billing stops.

9. Run `notebooks/05_spo_parameter_sweep.ipynb` locally. It loads the checkpoints and does all the evaluation.

## Monitoring progress
Run these on the instance, at the normal prompt. They are written for the coarse sweep: for the targeted sweep, replace `coarse` with `targeted`, `2160` with `625` and `sweep.log` with `targeted_sweep.log`.

**Leaving and returning to the sweep**
- Detach: hold `Ctrl` and press `b`, release both, then press `d`. The sweep keeps running (`Ctrl-b` + `d`).
- Return: `tmux attach -t sweep`. If `tmux new -s sweep` says `duplicate session: sweep`, the session already exists, so attach to it.
- Pressing `Ctrl-c` inside the session, or running `tmux kill-session`, stops the sweep.

**Count the finished permutations** (out of 2,160 for the coarse sweep):
```bash
ls ~/spo/models/sweeps/coarse/spo/*.pkl | wc -l
```

**Show done and remaining, refreshed every minute** (`Ctrl-c` closes only this counter):
```bash
watch -n 60 'done=$(ls ~/spo/models/sweeps/coarse/spo/*.pkl | wc -l); echo "$done done, $((2160 - done)) left"'
```

**Estimate the time left**, once at least one permutation has finished:
```bash
(cd ~/spo/models/sweeps/coarse/spo && n=$(ls *.pkl | wc -l) && elapsed=$(( $(date +%s) - $(stat -c %Y config.json) )) && echo "$n done, about $(( elapsed * (2160 - n) / n / 60 )) minutes left")
```
This is only valid on a first, uninterrupted run, as it times from when the sweep first started. It likely overestimates early on, because the lowest `risk_aversion` runs first and is the slowest. It also assumes each run takes about 1 minute.

**Follow the log** (`Ctrl-c` stops following):
```bash
tail -f ~/spo/sweep.log
```

**Re-attach to the tmux session**:
```bash
tmux attach -t sweep
```

**Reading the output**
- `Done N tasks` lines appear less often as the run goes on, so a quiet spell is normal.
- The `models/sweeps/coarse/spo: ... to run` line shows up late in the log, because piping to `tee` buffers it.
- `Solution may be inaccurate` is a solver warning. The sweep carries on using that solution.
- Failed permutations are not saved, so the count may stop below 2,160. The sweep reports them when it finishes.

## Notes
- **Resuming:** if the sweep stops, run the same command again. Only the unfinished permutations run.
- **Checkpoints:** they are lost if the instance is terminated, so keep it on-demand (not spot) and copy them back first. A stopped instance keeps them but still bills for its disk.
- **New IP:** if your own IP changes, update the stack with the new `SshCidr`. The instance's public IP changes after a stop and start.
- **Settings:** the sweep axes and worker count are in [configs.py](configs.py). Changing a fixed setting (e.g. `SPO_WINDOW`) raises an error against old checkpoints, so delete that stage's folder in `models/sweeps/` or change `CHECKPOINT_ROOT`.