# FlowWAM

This implementation accompanies *Relation-Mediated Attention for Cross-Modal Information Transfer*. This directory provides source code and experiment configurations. Install third-party dependencies and supply datasets and checkpoints locally. Upstream components retain their respective terms and attributions.

Main-paper Table 1 and supplementary Sections A, D, and H. The same RGB
relation bank feeds Wan's flow queries and the action stream. See
`diffsynth/models/rgb_pair_flow_action_amf.py`. Reverse in this snapshot
denotes EarlyQ. The 20K checkpoint from seed 42 is the reported checkpoint.
On the 2,000-episode protocol, Native scores 81.20% Clean and 85.40% Random.
EarlyQ scores 85.80% and 84.90%. These yield 83.30% and 85.35%, respectively.

Install the FlowWAM dependencies with `python -m pip install -r requirements.txt`
and `python -m pip install -e .`. Install RoboTwin in its simulator environment.
Supply Wan2.2-TI2V-5B and the RoboTwin RGB, flow, and action data. Put the Wan
assets in the location described at the top of `training/train.sh`.

```bash
DATASET_BASE_PATH=/path/to/robotwin RGB_PAIR_AMF=true bash training/train.sh
CHECKPOINT=/path/to/20k-checkpoint RGB_PAIR_AMF=true bash inference/start_server.sh
```

Use `RGB_PAIR_AMF=false` for Native. In the simulator environment,
`inference/robotwin_policy/eval.sh` installs the client policy and evaluates a
task. Set `EVAL_NUM_EPISODES=20` and run the script for each of the 50 tasks in
both the Clean and Random domains. Use the same task list and seeds for both paths.
