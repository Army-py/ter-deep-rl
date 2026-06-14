# TER — Conception de la récompense et qualité & sûreté des politiques de Deep RL

## Variantes de récompense

| Variante | Wrapper | Idée |
| --- | --- | --- |
| Baseline | `BaselineWrapper` | Condition de contrôle — récompense inchangée. |
| Sparse | `SparseRewardWrapper` | Seulement une récompense terminale de ±100 ; aucun signal dense. |
| Shaping | `PotentialShapingWrapper` | Shaping basé sur un potentiel `γΦ(s')−Φ(s)`, invariant pour la politique. |
| Safety | `SafetyPenaltyWrapper` | Pénalités explicites sur la vitesse et l'inclinaison excessives. |
| Misspecified | `MisspecifiedRewardWrapper` | Récompense fondée uniquement sur la proximité, qui induit du reward hacking. |

## Installation

Ce projet utilise [`uv`](https://docs.astral.sh/uv/) et Python 3.11.

```bash
uv sync
```

> **Note Box2D :** `gymnasium[box2d]` peut nécessiter une chaîne d'outils C/C++
> (et parfois `swig`) pour compiler `box2d-py` si aucun wheel n'est disponible
> pour votre plateforme. Sur Debian/Ubuntu : `sudo apt install build-essential swig`.

> **Version de LunarLander :** Le sujet du projet ciblait `LunarLander-v2`, mais
> les versions récentes de Gymnasium l'ont retiré au profit de `LunarLander-v3`,
> les configs utilisent donc `v3`. Les variantes de récompense sont indépendantes
> de la version.

> **GPU :** Chaque config possède un réglage `device: auto`. `auto` exécute PPO
> sur CUDA lorsqu'un GPU est disponible et revient au CPU sinon ; mettez-le à
> `cpu` ou `cuda` pour forcer un périphérique. Notez que pour la petite politique
> MLP utilisée ici, le CPU est souvent aussi rapide (voire plus rapide) qu'un GPU.

### Docker

Un `Dockerfile` et un `docker-compose.yml` fournissent un environnement
reproductible avec la chaîne d'outils Box2D déjà intégrée — sans `uv` ni
compilateur local :

```bash
docker compose build                       # construire l'image une fois
docker compose run --rm test               # lancer la suite de tests
docker compose run --rm experiment         # entraîner+évaluer la variante baseline
docker compose run --rm all                # entraîner+évaluer les cinq variantes
docker compose up tensorboard              # TensorBoard sur http://localhost:6006
```

Choisissez une autre variante en surchargeant la commande :

```bash
docker compose run --rm experiment \
  python scripts/run_experiment.py experiments/configs/sparse.yaml
```

Le code source, les configs et les sorties sont montés en bind-mount, donc les
modifications prennent effet sans reconstruction et `results/`/`figures/` sont
réécrits sur l'hôte.

## Lancer les expériences

Lancer une seule variante (entraîner → évaluer → sauvegarder les métriques) :

```bash
uv run python scripts/run_experiment.py experiments/configs/baseline.yaml
```

Lancer les cinq variantes en séquence et afficher un tableau comparatif :

```bash
uv run python scripts/run_all.py
```

### Cibles Make

Un `Makefile` encapsule les commandes courantes (lancez `make help` pour la
liste complète) :

```bash
make sync             # uv sync
make test             # lancer la suite de tests
make baseline         # entraîner + évaluer une variante nommée
make all              # entraîner + évaluer les cinq variantes
make run CONFIG=experiments/configs/safety.yaml   # config arbitraire
make tensorboard      # lancer TensorBoard sur results/
make clean-results    # supprimer les sorties d'expériences
```

Chaque exécution écrit dans `results/{variant_name}/` :

- `model.zip` — la politique PPO entraînée
- `metrics.json` — les métriques d'évaluation de la politique **finale** (voir ci-dessous)
- `metrics_history.json` — les mêmes métriques évaluées **tous les `eval_freq` pas**
  pendant l'entraînement, sous forme de tableau JSON étiqueté par `timestep`
  (réécrit après chaque évaluation, de sorte qu'un historique partiel survit à
  une exécution interrompue)
- `tensorboard/` — logs TensorBoard (courbes d'entraînement + métriques de sûreté `eval/`)

Consultez les logs avec :

```bash
uv run tensorboard --logdir results
```

## Métriques d'évaluation

Après l'entraînement, la politique est évaluée sur `n_eval_episodes` avec la
**vraie récompense de la tâche** (un environnement enveloppé par la baseline), et
les éléments suivants sont sauvegardés dans `metrics.json` :

- `mean_reward`, `std_reward` — statistiques de la récompense cumulée par épisode
- `mean_episode_length` — nombre moyen de pas par épisode
- `success_rate`, `crash_rate` — proportion d'épisodes avec atterrissage / crash
- `mean_impact_velocity` — vitesse moyenne `‖(vx, vy)‖` au contact avec le sol

## Structure du projet

```
src/ter/
  envs/reward_variants.py   # les 5 wrappers de récompense + registre
  envs/__init__.py          # fabrique make_env() (avec repli v2→v3)
  training/train.py         # entraînement PPO à partir d'une config YAML
  evaluation/evaluate.py    # rollout + calcul des métriques
  utils/callbacks.py        # SafetyEvalCallback (logging de sûreté TensorBoard)
experiments/configs/        # un YAML par variante
scripts/                    # run_experiment.py, run_all.py
tests/                      # tests unitaires des wrappers (aucun entraînement requis)
```

## Tests

```bash
uv run pytest
```
