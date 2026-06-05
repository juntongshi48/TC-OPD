# CS224R Project: Teacher-Contrastive On-Policy Distillation (TC-OPD)

## Overview

This repository contains the implementation of Teacher-Contrastive On-Policy Distillation (TC-OPD), a simple extension of G-OPD that incorporates feedback from both expert and anti-expert teachers during on-policy distillation.

The current implementation focuses on a controlled single-task setting: distilling mathematical reasoning capabilities using a math expert teacher while incorporating a coding teacher as an anti-expert.

## Environment Setup

This project is built on top of the [G-OPD](https://github.com/RUCBM/G-OPD) codebase and uses the Verl RL framework.

Please follow the installation instructions from the original repo.


## Running Experiments

### Math Expert + Coding Anti-Expert

To run the TC-OPD experiment in the single-task setting, execute the script `verl/examples/g_opd/run_qwen3-4b-tc-opd.sh`.