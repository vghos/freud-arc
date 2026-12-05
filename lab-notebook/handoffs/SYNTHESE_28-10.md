# Synthèse FREUD-ARC — état, corrections, leviers ×2/×3 (28/10/2026)

*Document de travail destiné à l'utilisateur et aux relecteurs externes (Kimi, Gemini, GPT). Tous les
chiffres sont lus à la source (soumissions, journaux, API Kaggle), pas estimés.*

---

## 1. Où on en est

- **Classement public (26/10, 4 868 équipes)** : nous ~1 999e, score **14,47**. Or ≥ 38,2 (19e),
  argent ≥ 32,3, bronze ≥ 31,0. 1 755 équipes ≥ 25 (copies du notebook public de Franzen).
- **Fin du concours : 2/11.** 1 soumission/jour (gratuite, mesure la plus précise mais **bruitée**).
  2 finales à choisir. **S4d (14,47) est verrouillée comme finale n° 1.**
- **Quota Kaggle GPU** : 1,36 h restantes, **refresh samedi 31/10 00:00 UTC → 30 h fraîches**. GPU =
  RTX PRO 6000 96 Go (identique à Colab G4).

---

## 2. La vérité qui dérange : depuis S4d, tout ce qu'on a ajouté a régressé

| Soumission | Contenu | Score | vs S4d |
|---|---|---|---|
| **S4d** | base + harnais (refus des appels sans action `FREUD_AGIR=5`) | **14,47** | référence |
| S8 | base + variante de harnais | 13,13 | −9 % (**dans le bruit**) |
| S7b | S4d + `FREUD_PIED` (consigne d'action à chaque tour) + flux + … | 10,59 | **−27 %** |
| S9 | S8 + **LoRA v6** fusionnée | 9,44 | **−35 %** |

- **Le bruit du classement est estimé à 12-26 %** (~55 jeux publics). Donc S8 vs S4d (−9 %) est
  **indécidable**. Mais S7b (−27 %) et S9 (−35 %) sont **de vraies régressions**.
- **Conséquence brutale** : notre high-water mark est la version la plus **ancienne et la plus
  simple**. Le paquet de « leviers de harnais » qu'on a empilés (S6→S7), **et** la LoRA v6, ont fait
  **baisser** le score. Le problème n° 1 n'est pas un levier manquant — c'est que **notre boucle
  d'itération ajoute des choses qui régressent, et qu'on mesure dans le bruit.**

---

## 3. Ce que font les leaders, et où on a divergé (« Opus explore ailleurs »)

Les leaders (or ≥ 38, soit **×2,6 notre score**) gagnent sur **deux piliers** :
1. **Un harnais efficace** : peu d'appels par niveau (public ≈ 21, nous ≈ 67), beaucoup d'actions par
   appel (public 3,9, nous 1,3), un contexte long réutilisé.
2. **Du post-entraînement** (fine-tune du modèle sur le comportement ARC) — probable chez threerabbits
   (Yi-Chia Chen) et Tufa (Pressman).

**Notre bilan honnête par rapport à ces deux piliers :**

- **Pilier 1 (harnais) — ALIGNÉ sur les leaders, pas « ailleurs ».** Chaque levier du code cite une
  mesure contre l'agent public (`UN_APPEL`, `SANS_ETAT`, `AGIR`, `PIED`, fenêtre glissante…). Ce
  n'est pas de l'exploration hors-sol. **Mais** on a sur-itéré : les ajouts récents (S6/S7) régressent
  → il faut **geler** ce qui marche (S4d) et arrêter d'empiler.
- **Pilier 2 (post-entraînement) — BON pilier, exécuté SUR LE MAUVAIS OBJECTIF.** La LoRA v6 a
  **amélioré la NLL** réservée (−8 %) **et fait BAISSER le score** (S9 9,44). Preuve nette : optimiser
  la vraisemblance du prochain jeton **n'est pas** optimiser le jeu. On a fait la bonne technique avec
  la mauvaise cible.
- **Les vraies divergences « ailleurs » (toutes perdantes ou spéculatives) :**
  - **D1 (modèles du monde générés)** : 0 valide, 184/184 tirages coupés à 16 000 jetons → abandonné.
  - **v5.3 (auto-modèle)** : nuisible en l'état (même limite de jetons).
  - **cosinus (arrêt des réflexions redondantes)** : gain sûr 2,1 %, trop faible → quasi mort.
  - **cercles / sphères (géométrie)** : pas de levier validé ; **sa seule retombée concrète = les 89
    exemples perturbés** (rotations, recolorations) dans le jeu d'entraînement v3 (augmentation de
    données). YaRN « sans objet » (la fenêtre n'est jamais atteinte).

**→ Ta critique est juste, mais précisée :** on n'explore pas « à côté » sur le harnais (c'est aligné).
On a exploré à côté sur **D1 / cosinus / géométrie**, et on a **raté la cible** du post-entraînement.

---

## 4. Ta thèse est correcte : meilleur harnais AVANT l'entraînement

> « L'entraînement est censé renforcer l'agent ; il doit être court et porter le max d'info. »

- **Un fine-tune grave le comportement des traces qu'on lui donne.** Entraîner sur des traces d'un
  harnais qui gaspille des appels (inspection pure, 1,3 action/appel) = **graver le gaspillage**.
- La v6 le confirme : entraînée pour imiter nos traces (objectif NLL), elle a **baissé** le jeu.
- **Le bon ordre :** (1) geler/affiner le harnais sur une mesure fiable → (2) **régénérer** les données
  d'entraînement avec ce harnais → (3) entraîner **court**, sur les exemples les plus **informatifs**,
  pour renforcer le **jeu efficace** (peu d'appels, beaucoup d'actions justes), **pas** la NLL.

---

## 5. Leviers ×2/×3, classés par force de preuve

| # | Levier | Pilier | Preuve | Coût | Attendu |
|---|---|---|---|---|---|
| 1 | **Fiabiliser la mesure** : juger tout changement sur le banc 25 jeux (samedi, gratuit) AVANT soumission, pas sur le classement bruité | méthode | les 3 régressions ci-dessus sont peut-être des artefacts de bruit ; sans mesure fiable on avance à l'aveugle | 0 € (banc gratuit) | débloque tout le reste |
| 2 | **Post-entraînement sur la BONNE cible** : court, données d'un bon harnais, objectif = renforcer le jeu efficace (pas la NLL) | leaders | v6 : NLL −8 % mais score −35 % | 65 u Colab **ou** samedi Kaggle gratuit | le plus gros potentiel (×2) |
| 3 | **Corriger le rapport d'action** (perception) : barre du bord décrite comme objet 15,5 %, lignes coupées 12 %, « N identical ambiguous » 9 %, animation à rebours 7 %, chiffres collés | harnais | relecture n° 10, convergente (4 agents) | 0 € | retire des faux signaux qui trompent le modèle |
| 4 | **Geler S4d** et ne réintroduire un levier de harnais que s'il bat S4d sur le banc 25 jeux | méthode | S7b −27 % | 0 € | stoppe l'hémorragie |
| 5 | Prompt de rôle (raisonnement abstrait) | — | consignes mesurées 3× sans effet sur l'action ; pari sur la qualité du raisonnement | 0 € | à tester, incertain |
| — | D1 / cosinus / YaRN | « ailleurs » | tous perdants/nuls | — | **abandonner** |

---

## 6. Décision : lancer la v7 maintenant (Colab, ~65 u) ou samedi (Kaggle, gratuit) ?

- La v7 utilise **le même pipeline que la v6** (objectif NLL, `ajuste_budget`, cibles `attn`) sur des
  données proches (745 ex, 89 perturbés, **D1 = 0**). La v6 a régressé.
- La porte **E102** protège (v7 n'est finale que si elle **bat la base** sur le banc 25 jeux).
- **Recommandation : NE PAS brûler 65 unités Colab sur ce pipeline tel quel.** D'abord (gratuit) :
  corriger le rapport d'action (#3), préparer le banc fiable (#1). Puis **entraîner la v7 samedi sur le
  quota Kaggle gratuit** — en reconsidérant l'objectif (#2 : renforcer le jeu, pas la NLL). Ça
  **économise tes ~65 unités** et suit ta propre thèse « meilleur harnais d'abord ».
- Si tu veux quand même lancer maintenant : c'est gated par E102, donc pas dangereux pour le score,
  mais c'est un pari à ~65 u sur un pipeline qui a déjà échoué une fois.

---

## 7. Questions à poser aux agents externes

*(Kimi pour arbitrer, Gemini pour auditer les chiffres, GPT pour contredire.)*

1. **Objectif d'entraînement** : comment renforcer le **jeu efficace** (peu d'appels, actions justes)
   plutôt que la NLL ? Reward-weighted / rejet-sampling sur les traces qui franchissent vite un
   niveau ? DPO entre une trace efficace et une trace gaspilleuse du même niveau ?
2. **Le paradoxe v6** (NLL −8 % mais score −35 %) : surapprentissage ? dérive du texte générique ?
   mauvaise pondération (réflexion vs action) ?
3. **Mesure** : avec un classement à 12-26 % de bruit sur ~55 jeux, comment décider un changement de
   façon fiable avant la soumission ? Taille de banc interne nécessaire ?
4. **Le gap des leaders** (×2,6) : qu'est-ce qui, structurellement, nous manque vs threerabbits/Tufa —
   post-entraînement, architecture de boucle, ou perception ?
