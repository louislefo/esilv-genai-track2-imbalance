# Guide Complet du Projet — Track 2 : Class Imbalance & Generative Rebalancing

Ce document explique **de A a Z** tout ce qui a ete fait dans le projet `Track2_Class_Imbalance.ipynb`, en langage simple et concret, pour que les 3 membres du groupe comprennent parfaitement chaque etape, chaque algorithme et chaque graphique.

---

## 1. Quel est le probleme pose par le sujet ?

Dans beaucoup de vrais problemes d'IA, certaines classes sont tres rares :
- En **cybersecurite (`CasinoLimit`)** : la majorite du trafic reseau est normal (`BENIGN`, 61.6%), tandis que les attaques (`T1046` scan reseau : 25.4%, `T1078` comptes compromis : 13.0%) sont moins frequentes. C'est un **desequilibre faible**.
- En **medecine (`DermaMNIST`)** : la majorite des grains de beaute sont benins (`nv`, 4 693 images = 67%), alors que certaines lesions rares comme le `dermatofibroma` (`df`) n'ont que **80 images** (1.1%) et les `vascular lesions` (`vasc`) seulement **99 images** (1.4%). C'est un **desequilibre extreme**.

**Le piege classique :** si un classifieur predit toujours la classe majoritaire, il obtient deja une bonne *Accuracy* (ex : 67% sur DermaMNIST sans rien apprendre !), mais il **rate les cas critiques** (cancers / attaques).

**La question du projet :** le reflexe habituel consiste a **reequilibrer le jeu d'entrainement** pour que chaque classe ait autant d'exemples que la plus grande classe. Est-ce que generer des donnees synthetiques avec des **modeles generatifs (VAE, GAN, Diffusion)** fait mieux que des **methodes classiques simples (Oversampling, SMOTE, Data Augmentation)** ?

---

## 2. Les 3 regles d'or du protocole experimental

1. **Test set intouchable :** on ne modifie et on n'equilibre JAMAIS le jeu de test. Toutes les notes finales sont calculees sur des vraies donnees dans leurs proportions naturelles.
2. **Zero Data Leakage (fuite de donnees) :** le `StandardScaler`, `SMOTE`, les augmentations et les modeles generatifs (`VAE`, `GAN`, `Diffusion`) sont entraines **uniquement sur le `train`**.
3. **Equilibrage par ajout uniquement :** on ne supprime jamais d'exemples de la classe majoritaire (`undersampling` interdit). On complete uniquement les classes minoritaires jusqu'a atteindre la taille de la classe majoritaire (`120 270` lignes/classe sur `CasinoLimit` ; `4 693` images/classe sur `DermaMNIST`).

---

## 3. Difference entre Algorithmes Classiques et Modeles Generatifs (avec exemples)

### A. Algorithmes Classiques (reutilisent ou transforment les vraies donnees)
Ils n'apprennent pas de modele probabiliste complexe : ils sont rapides, deterministes et n'inventent pas de nouvelles textures.

1. **Random Oversampling (Tabulaire & Images) :**
   - *Principe :* on tire au sort avec remise dans les vrais exemples minoritaires pour les dupliquer.
   - *Exemple concret :* sur `DermaMNIST`, on recopie les 80 images de `df` environ 58 fois chacune pour arriver a 4 693.
   - *Limite :* aucune nouvelle information -> le reseau risque de memoriser (overfitter) les 80 images exactes.
2. **SMOTE (Tabulaire : `CasinoLimit`) :**
   - *Principe :* pour un point minoritaire $x_i$, on prend un de ses $k$ plus proches voisins $x_{nn}$ de la meme classe et on cree un point intermediaire sur le segment qui les relie : $x_{new} = x_i + \lambda (x_{nn} - x_i)$ avec $\lambda \in [0, 1]$.
   - *Exemple concret :* entre un flux `T1078` de 400 bytes et un autre de 500 bytes, SMOTE cree un flux a 445 bytes.
   - *Astuce categorie :* apres interpolation, on projette la colonne `protocol` sur le one-hot le plus proche (`argmax`).
3. **Classic Image Augmentation (`DermaMNIST`) :**
   - *Principe :* on applique des transformations geometriques et colorimetriques qui ne changent pas le diagnostic medical (retournement horizontal/vertical, rotation jusqu'a 90 degres, leger changement de luminosite/contraste).
   - *Exemple concret :* une photo de lesion cutanee tournee de 90 degres reste exactement la meme lesion, avec une vraie texture de peau intacte.

### B. Modeles Generatifs (apprennent la distribution $p(x \mid y)$ pour inventer de nouveaux exemples)
Tous nos modeles sont **conditionnels** : on leur donne la classe `y` souhaitee en entree pour generer specifiquement les classes minoritaires.

1. **Conditional VAE (`TabCVAE` / `ConvCVAE`) :**
   - *Principe :* un Encodeur compresse `(x, y)` vers un espace latent gaussien `z` (moyenne $\mu$, variance $\sigma^2$), puis un Decodeur reconstruit `x` a partir de `(z, y)`. Pour generer, on tire $z \sim \mathcal{N}(0, I)$ et on decode avec le label `y`.
   - *Adaptation tabulaire :* on utilise une **loss hybride** = `MSE` sur les 3 variables numeriques standardisees + `Cross-Entropy` sur les 4 protocoles + divergence `KL`.
   - *Comportement typique :* tres stable a entrainer, mais la loss de reconstruction moyenne les possibilites -> **images floues** sur `DermaMNIST`.
2. **Conditional WGAN-GP (`TabCGAN` / `cDCGAN`) :**
   - *Principe :* un Generateur `G(z, y)` tente de tromper un Critique `D(x, y)` qui distingue vrai et faux. On utilise la distance de **Wasserstein + Gradient Penalty (`lambda = 10`)** au lieu d'un GAN basique pour eviter les instabilites.
   - *Adaptation tabulaire :* la sortie protocole du Generateur passe par **Gumbel-Softmax**, une astuce qui permet de choisir une categorie discrete tout en laissant passer les gradients lors de la retropropagation.
   - *Adaptation image :* **Projection Discriminator** (produit scalaire entre les features de l'image et l'embedding de la classe `y`) + `GroupNorm`.
   - *Comportement typique :* images plus nettes que le VAE, mais tres sensible au manque de donnees (**mode collapse / artefacts** sur 80 images).
3. **Conditional DDPM (`TabCDDPM` / `CondUNetDDPM`) :**
   - *Principe :* on ajoute progressivement du bruit gaussien sur `T = 200` etapes, et le reseau apprend a predire ce bruit a partir de l'image bruitee `x_t`, du temps `t` et de la classe `y`.
   - *Adaptation tabulaire :* MLP residuel conditionne sur `(t, y)` diffusant les 7 colonnes (le one-hot protocole est centre dans `[-1, 1]` puis decode via `argmax`).
   - *Adaptation image :* **U-Net conditionnel** (comme en TD3) enrichi avec **Classifier-Free Guidance** (10% d'effacement du label pendant l'entrainement pour guider plus fort la classe a la generation) et **echantillonnage rapide DDIM** (25 a 50 etapes au lieu de 200).
   - *Comportement typique :* meilleur modele generatif en qualite d'image, car le U-Net partage ses filtres visuels entre toutes les classes.

---

## 4. Pre-traitement et Split : les pieges que nous avons evites

### Sur `CasinoLimit` (Tabulaire)
1. **Colonne `duration` mixte :** 90 000 lignes sont au format `"00:00:01.279"` et 188 981 lignes sont au format `"0.0"`. Notre parser convertit les deux proprement en secondes decimales `>= 0`.
2. **Distributions tres asymetriques (`skewed`) :** `bytes` a une mediane de 60 mais un maximum de 999 038 ! On applique `log1p(x)` puis `StandardScaler` (fitte sur `train` uniquement). A la generation, `inverse_transform()` applique `expm1`, borne `>= 0`, arrondit `packets >= 1` et fait `argmax` sur `protocol`.
3. **Pourquoi un split chronologique par classe (70/15/15) ?**
   - Si on trie tout le fichier par `timestamp` et qu'on coupe a 70% / 15% / 15%, les 70% premiers ne contiennent **aucune attaque `T1078`** et les 30% derniers ne contiennent **aucun trafic `BENIGN`** !
   - En coupant **chronologiquement a l'interieur de chaque classe**, on garde les proportions exactes (`61.6% / 25.4% / 13.0%`) dans `train/val/test` tout en empechant les rafales de paquets consecutifs de fuiter entre `train` et `test`.

### Sur `DermaMNIST` (Images)
- Splits officiels respectes (`7 007` train / `1 003` val / `2 005` test) aux deux resolutions `64x64` et `128x128`.
- Pixels normalises dans `[0, 1]` pour le CNN et le VAE, et `[-1, 1]` pour le GAN et la Diffusion.

---

## 5. Comment lire les metriques et nos 14 graphiques

### Niveau 1 : Evaluation A Priori (Qualite des donnees generees)
- **`02_casinolimit_marginals_T1078.png` :** compare les histogrammes reels vs synthetiques + **distance de Wasserstein** (plus c'est proche de 0, plus la distribution est fidele).
- **`08_casinolimit_corr_diff.png` :** verifie si les correlations entre `bytes`, `packets` et `duration` sont conservees (un bon modele garde une erreur MAE proche de 0).
- **`03_casinolimit_pca_dcr_T1078.png` & `07_derma_*_pca_dcr_df.png` :**
  - **PCA 2D :** montre si le nuage synthetique recouvre bien le nuage reel.
  - **DCR (Distance to Closest Record) :** distance au plus proche voisin reel. Si la courbe est collee a 0 = le modele recopie le train ; si elle est tres loin = le modele genere n'importe quoi.
- **`06_derma_*_grid_df_80samples.png` & `13_derma_64_nearest_neighbors_df.png` :** preuve visuelle directe sur la classe `df` (80 images) montrant le flou du VAE, les artefacts du GAN et le meilleur compromis de la Diffusion face a leur plus proche voisin reel.

### Niveau 2 : Evaluation A Posteriori (Performance sur le Test Set Reel)
- **Pourquoi ne pas regarder l'Accuracy seule ?** Sur `DermaMNIST 64x64`, `original` a **74.7% d'Accuracy** mais seulement **8.7% de Recall sur `df`** !
- **Macro-F1 (metrique principale) :** moyenne non ponderee du F1-score de chaque classe. Une classe rare a 80 images pese autant que la classe majoritaire a 4 693 images.
- **Balanced Accuracy :** moyenne du Recall de chaque classe.
- **Matrices de confusion (`09` et `12`) & Heatmaps Recall/Precision (`11`) :** montrent le **prix du reequilibrage** : gagner du Recall sur les classes rares fait souvent baisser la Precision (plus de faux positifs sur la classe majoritaire).

---

## 6. Synthese des Resultats a Retenir

1. **Desequilibre faible (`CasinoLimit`, 18 modeles) :** `RandomForest` et `CatBoost` sont deja a **0.9937 de Macro-F1** sans equilibrage. Reequilibrer n'est pas necessaire ; `SMOTE` et `Diffusion` arrivent ex-aequo a `0.9938`.
2. **Desequilibre extreme (`DermaMNIST`, 12 CNN) :**
   - `64x64` : `original` (`0.4835`) < `vae` (`0.4022`) < `gan` (`0.4281`) < `oversampling` (`0.5082`) < `diffusion` (`0.5136`) < **`classic_aug` (`0.5543`)**.
   - `128x128` : `original` (`0.4976`) -> `classic_aug` reste largement premier (**`0.5484`**), tandis que **les 3 modeles generatifs baissent tous** (`vae` `0.3625`, `gan` `0.3897`, `diffusion` `0.4838`) a cause du fleau de la dimension (4x plus de pixels avec toujours 80 images pour `df`).
3. **Message critique final :** un modele generatif n'est pas une baguette magique contre le desequilibre de classes. Quand une classe n'a que 80 images, une simple augmentation geometrique (`classic_aug`) qui preserve la physique/texture reelle bat systematiquement VAE, GAN et Diffusion.
