# IsaacSim stuff
## IsaacSim Models
Contains variety of .usd model files for the project.
## IsaacLab
(prob deprecated, demos made for isaaclab 4.5.0 haha. We'll update at some point...)
Contains test environments for IsaacLab.


- Windows:
isaaclab.bat -p scripts/reinforcement_learning/rl_games/train.py --task=Isaac-Masi-LogIK-Play-v0 --num_envs 32
- Linux:
./isaaclab.sh -p scripts/reinforcement_learning/rl_games/train.py --task=Isaac-Masi-LogIK-Play-v0 --num_envs 32  

## License

Apache-2.0 (see `LICENSE`), except third-party material:
- `IsaacLab/sand_teleop/assets/small_KLT.usd` is a scaled-down NVIDIA Isaac Sim KLT bin asset and stays under NVIDIA's license.
- Files with an Isaac Lab `SPDX-License-Identifier: BSD-3-Clause` header keep that license.
