# Reward-Shaped Deep Q-Learning for Multi-Agent Gameplay in Pacman Capture the Flag

Tong Wu · HKUST · COMP5214 / ELEC5680, Advanced Deep Learning Architectures · 2023

This course project trains two agents for Berkeley's Pac-Man Capture the Flag contest. The agents use the same deep Q-network architecture with different reward functions for offense and defense. The shaped rewards provide more frequent feedback than the game score alone.

## Results

The final report evaluates DeepTeam against three opponents in 20 games per matchup.

| Opponent | DeepTeam wins |
| --- | ---: |
| `baselineTeam` | 19 / 20 |
| `myTeam` | 19 / 20 |
| `myTeam_github` | 6 / 20 |

The results show that performance varied substantially with opponent strength. The report discusses generalization across opponents and maps.

## Materials

- [Final report](materials/final-report.pdf)
- [Presentation slides](materials/presentation-slides.pdf)
- [Gameplay demo, 36 seconds](materials/gameplay-demo.mp4)
- [Project page](https://wtree101.github.io/projects/pacman-dqn/)

## Code

| Path | Contents |
| --- | --- |
| [`JustTry_new/DQN.py`](JustTry_new/DQN.py) | Q-network architecture |
| [`JustTry_new/pacmanDQN_alter_final.py`](JustTry_new/pacmanDQN_alter_final.py) | Training agents and reward functions |
| [`JustTry_new/pacmanDQN_alter_final_trained.py`](JustTry_new/pacmanDQN_alter_final_trained.py) | Agents that load the trained checkpoints |
| [`JustTry_new/commands.txt`](JustTry_new/commands.txt) | Commands recorded during the original experiments |

The game environment is from the [UC Berkeley AI Pac-Man contest](http://ai.berkeley.edu/contest.html). The network and feature design drew on the [Applied AI Collective Pac-Man DQN implementation](https://github.com/applied-ai-collective/Pacman-Deep-Q-Network).
