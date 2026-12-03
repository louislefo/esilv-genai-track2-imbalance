# Guide de Presentation Orale (5 minutes) — Track 2 : Class Imbalance

**Equipe :** Louis Le Forestier, Daphne Cortesse, Baptiste Julie  
**Format de l'oral (15 min) :**
1. **5 min :** Presentation chronometree (~1 min 40 s par personne)
2. **5 min :** Questions sur la presentation (note d'equipe : 5/20)
3. **5 min :** Questions individuelles sur les parties de chacun (note individuelle : 5/20)

---

## Decoupage exact des 5 minutes (Qui dit quoi + Quel graphique montrer)

### Partie 1 — Louis Le Forestier (0:00 -> 1:40) : Probleme, Protocole & Resultats Tabulaires (`CasinoLimit`)

**Graphiques / Tableaux a montrer :**
- `artifacts/figures/00_classical_vs_generative_schema.png` (difference Classique vs Generatif)
- `artifacts/figures/01_casinolimit_eda.png` (desequilibre faible + preuve visuelle de la separation temporelle des classes)
- `artifacts/figures/04_casinolimit_18models_macro_f1.png` + `08_casinolimit_corr_diff.png`

**Mots-cles a placer absolument :**
- **3 regles strictes :** test set 100% reel et intact, zero data leakage (fit sur train uniquement), equilibrage par generation sans jamais supprimer la classe majoritaire.
- **Split chronologique par classe (70/15/15) :** expliquer en 1 phrase que le split temporel global est impossible car `BENIGN` s'arrete 15h avant `T1046` et `T1078` est absente des 70% premiers timestamps.
- **Adaptation tabulaire :** `duration` mixte (`hh:mm:ss` + `0.0`), `log1p` + `StandardScaler` sur les variables asymetriques, One-Hot 4 colonnes sur `protocol` ; **loss hybride MSE+CE** pour `TabCVAE`, **WGAN-GP + Gumbel-Softmax** pour `TabCGAN`, **MLP DDPM** pour `TabCDDPM`.
- **Verdict `CasinoLimit` :** sur un desequilibre faible (61.6% / 25.4% / 13.0%), `CatBoost` et `RandomForest` atteignent deja **0.9937 de Macro-F1** et **100% de recall sur `T1078`** sans reequilibrage. Reequilibrer est quasi inutile ici, et le `GAN` degrade meme le `MLP` (`0.9924 -> 0.9891`) en ajoutant des faux positifs.

---

### Partie 2 — Daphne Cortesse (1:40 -> 3:20) : Desequilibre Extreme (`DermaMNIST`), Methodes Classiques & Qualite Visuelle (VAE / GAN)

**Graphiques / Tableaux a montrer :**
- `artifacts/figures/05_dermamnist_eda_counts.png` (desequilibre extreme : 4 693 `nv` vs **80 `df`** et 99 `vasc`)
- `artifacts/figures/06_derma_64_grid_df_80samples.png` (grille visuelle reel vs VAE vs GAN vs Diffusion sur les 80 images de `df`)
- `artifacts/figures/13_derma_64_nearest_neighbors_df.png` (paires image synthetique vs plus proche voisin reel)

**Mots-cles a placer absolument :**
- **Defi extreme :** il faut generer **4 613 images** de `dermatofibroma` a partir de seulement **80 vraies images** (ratio x58).
- **Methodes classiques :** `RandomOverSampler` (duplication exacte -> overfitting), `SMOTE` (interpolation lineaire tabulaire), `Classic Augmentation` (flips, rotations 90 deg, leger color jitter -> **preserve la vraie texture dermatoscopique sans rien halluciner**).
- **Audit visuel A Priori (VAE vs GAN sur 80 images) :**
  - `ConvCVAE` : entrainement stable, mais moyenne les modes -> **images trop floues**, perte des details de texture (Macro-F1 chute a **0.4022**).
  - `cDCGAN` (Projection WGAN-GP) : plus net que le VAE mais **instable / mode collapse partiel** sur 80 images (Macro-F1 a **0.4281**).
- **Verdict :** avec 80 exemples, un modele generatif appris de zero ne peut pas inventer une diversite medicale realiste.

---

### Partie 3 — Baptiste Julie (3:20 -> 5:00) : Diffusion (`CondUNetDDPM`), CNN `64x64` vs `128x128` & Reponses aux 5 Questions Cles

**Graphiques / Tableaux a montrer :**
- `artifacts/figures/10_derma_64_vs_128_comparison.png` (graphique phare : `64x64` vs `128x128`, Accuracy vs Balanced Acc vs Macro-F1)
- `artifacts/figures/11_derma_per_class_recall_precision.png` (heatmaps Recall / Precision sur les 7 classes)
- `artifacts/figures/12_derma_confusion_matrices.png` + `07_derma_64_pca_dcr_df.png`

**Mots-cles a placer absolument :**
- **L'Accuracy ment :** sur `DermaMNIST 64x64`, `original` affiche **74.7% d'accuracy**, mais seulement **45.6% de Balanced Accuracy**, **0.4835 de Macro-F1**, et **8.7% de recall sur `df`** (21 lesions sur 23 ratees !).
- **Gagnant absolu = `classic_aug`** (`0.5543` en 64x64, `0.5484` en 128x128) : +7.1 pts de Macro-F1 et recall `df` qui passe de **8.7% a 43.5%**.
- **Meilleur generatif = Diffusion (`CondUNetDDPM` + CFG + DDIM)** : **0.5136** en 64x64 (bat l'`oversampling` `0.5082`, `GAN` `0.4281` et `VAE` `0.4022`) car le U-Net partage ses poids entre les 7 classes.
- **Effet resolution (`64x64` -> `128x128`, fleau de la dimension) :** multiplier par 4 le nombre de pixels fait **chuter les 3 modeles generatifs** (`Diffusion` 0.514 -> 0.484, `GAN` 0.428 -> 0.390, `VAE` 0.402 -> 0.363), alors que `classic_aug` reste stable (`0.548`).
- **Prix du reequilibrage :** augmenter le recall des classes rares cree **plus de faux positifs** (ex : le recall de la classe majoritaire `nv` chute de **93.1% a 78.7%** en `oversampling`).

---

## Questions Individuelles Probables du Jury (Preparation 5 min)

### Pour Louis (Tabulaire & Pipeline)
- *Pourquoi ne pas avoir fait un split temporel global sur CasinoLimit ?* -> Parce que `BENIGN` et les attaques `T1046`/`T1078` sont dans des fenetres temporelles disjointes : un split global met 0% de `T1078` dans le train et 0% de `BENIGN` dans le test. Le split chronologique par classe garde les proportions naturelles tout en evitant la fuite de rafales consecutives.
- *Comment le GAN gere-t-il la colonne categorielle `protocol` ?* -> Avec **Gumbel-Softmax** en sortie du generateur pour garder le gradient differentiable pendant l'entrainement, puis `argmax` a la generation.
- *Que mesure le DCR (Distance to Closest Record) ?* -> La distance euclidienne entre chaque point synthetique et son plus proche voisin reel du train : trop petit = copie/memorisation, trop grand = echantillon hors distribution.

### Pour Daphne (Classique & VAE/GAN Images)
- *Pourquoi `classic_aug` bat-il largement VAE et GAN sur DermaMNIST ?* -> Les lesions cutanees sont invariantes par rotation et miroir : `classic_aug` cree de la diversite tout en gardant 100% de vraies textures de peau, sans flou ni artefacts.
- *Pourquoi le VAE produit-il des images floues ?* -> La loss MSE/L1 moyenne les pixels possibles pour un meme code latent `z`, et la regularisation KL pousse la distribution latente vers une gaussienne standard.
- *Pourquoi avoir utilise un Projection WGAN-GP plutot qu'un GAN standard ?* -> La distance de Wasserstein + Gradient Penalty (`lambda=10`) stabilise les gradients et reduit le mode collapse, et le produit scalaire avec l'embedding de classe (*projection discriminator*) renforce le conditionnement de classe.

### Pour Baptiste (Diffusion, CNN & Synthese)
- *Pourquoi la Diffusion bat-elle VAE et GAN sur les images ?* -> Le debruitage iteratif par U-Net evite le flou du VAE et l'instabilite adversariale du GAN ; de plus, la *Classifier-Free Guidance* (10% dropout du label) renforce la fidelite a la classe demandee.
- *Pourquoi les scores generatifs baissent-ils en `128x128` ?* -> On passe de 12 288 a 49 152 dimensions (x4 pixels) avec toujours seulement 80 images de `df` : estimer une densite en tres haute dimension avec si peu d'exemples amplifie l'overfitting et les artefacts.
- *Faut-il toujours reequilibrer un dataset ?* -> Non : en desequilibre faible (`CasinoLimit`), les arbres (`CatBoost`/`RF`) n'en ont pas besoin ; en desequilibre fort (`DermaMNIST`), il faut privilegier `classic_aug` (ou ajuster les seuils/poids de classes) avant d'entrainer des modeles generatifs lourds.
