---

#### 3. `artifact-03-pulsepoint/README.md`
```markdown
# PulsePoint — Personal Wellness & Relational Baseline Engine

A re-engineered personal recovery and baseline tracker built around everyday metrics anyone can measure—resting pulse, sleep hours, daily steps, and energy level—backed by a normalised `SQLite` schema and an interpretable baseline engine.

**Live Interactive Workbench:** [Try PulsePoint in Your Browser](https://portfolio.blessingredxmongwe42.workers.dev/artifacts/pulsepoint.html)

## Overview
Originally prototyped as an Honours database project, **PulsePoint** was redesigned around human-centred requirements: replacing hard-to-measure clinical inputs with quick daily check-ins, enforcing relational integrity in `SQLite`, and learning each individual's rolling personal baseline rather than relying on generic textbook averages.

> *Note: Designed as an educational software engineering and database systems project for personal trend visualisation—not a clinical diagnostic tool.*

## Key Capabilities
- **Normalised Relational Schema (3NF):** Separates user profiles (`users`) from time-series entries (`daily_checkins`) with `FOREIGN KEY` cascading rules, domain `CHECK` constraints, and a composite B-Tree index on `(user_id, recorded_at DESC)`.
- **Personal Rolling Baseline Engine:** Evaluates Z-score deviations against an individual's own resting pulse and sleep history.
- **Compact Pure-Python Autoencoder:** Compresses four daily recovery signals into two latent factors to detect unusual multivariate shifts without external ML frameworks.

## Usage
```bash
# Initialise the SQLite database with sample check-ins and run baseline analysis
python pulsepoint.py --seed