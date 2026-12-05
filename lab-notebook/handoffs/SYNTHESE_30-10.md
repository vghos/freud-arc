# Synthèse du 30/10 : pré-vol Colab et harnais à 95-100 % (AVO, Prime Agent, Continual Harness, VISTA, Tycho)

## 0 quater. Mise à jour, 17:15 UTC : le plan final du banc (E121, E122)
- **Pas de couche de coupe :** un plafond par tour rend 3 à 7 % des jetons, sans redite à retirer. F7 joue le rôle attendu de ThinkingCap : ~×1,4 jeton sans changer une pensée.
- **T\* = 0,3 :** seule température qui passe la règle d'E118 (acceptation +5,1 %).
- **Accords de l'utilisateur :** F7, le banc et les options experts et début de niveau. La boucle enchaîne tout, F7 part seule après la première vague si E120 passe.
- **La note de F7 mesurera le lien entre jetons et score sur les jeux cachés :** ~31 donne raison au livre, ~42 à notre mesure sur 25 jeux.
- Cette section prime sur les suivantes pour le plan ; le détail est dans E121 et E122 du journal.

## 0. Mise à jour, 09:30 UTC : F6 = 16,62 → ThinkingCap abandonné
- F6 (F5 + ThinkingCap) = **16,62** contre 24,09 pour F5, soit −7,47 points (−31 %). La règle écrite avant (E110 : F6 ≤ F5 − 3) **abandonne ThinkingCap**.
- **F7 repasse sur les poids d'Intel** : F5 + NVFP4 + 16 places + échéance recalée (`kaggle/franzen_f7/genere.py`).
- Les verdicts du pré-vol sur le FP8 en ligne et le seuil 0,9 restent valables : ce sont des effets du moteur, qui ne dépendent pas des poids.
- **L'effort, si.** Intel réfléchit plus longuement que ThinkingCap. Il est remesuré sur Intel (E117, `freud-arc-colab-preflight_effort.ipynb`, ~1 h, ~9 unités).
- Leçon : moins de réflexion par action ne compense pas ce qu'elle coûte en qualité sur ARC. Le levier « jetons » doit passer par **plus de débit** (NVFP4, places) ou par **moins de pertes** (R1 à R3), pas par moins de réflexion.

## 0 ter. Mise à jour, 14:45 UTC : le livre de leoprovorov change le plan (E120)
**Cette section prime sur toutes les autres.** « The Book of Ideas » : 145 expériences sur la même base que nous, données au 29/10.

- **Le bruit :** Franzen inchangé = 27,6 ± 3,1 (23,85 à 31,73). F2 et F5 sont dans le bruit ; F6 (16,62) en sort nettement. Un seul tirage ne classe pas deux versions.
- **Danger pour F7 :** 14 requêtes = 21,49 au classement contre 28,04 ; 12 flux + invites compactées = −7 à −8 points en caché. Hypothèse : en FP8, le cache sature dès que toutes les places sont occupées, ce que leurs tests à 10 jeux ne voient pas. Le NVFP4 corrige ce point, mais **F7 doit le prouver sur 25 jeux avant d'être soumise**.
- **Plan du banc :** `temoin` (F7), `f5` (référence), `mem` (F7 + mémoire des niveaux sans rupture du cache), `tp` (F7 + T\*), 2 tirages chacun. **R1 et R3 sont retirées.**
- **Ce qu'il faut attendre de F7 :** l'élasticité d'E109 était surestimée. Prévision révisée : **30-34** si le cache tient. Le saut vers 50+ de xz ne s'explique pas par ce seul levier.
- **Corrections de nos conclusions :** la chance de franchir est plate jusqu'à ~70 k jetons sur un niveau, puis chute (0,14, 0,05, 0) ; la fenêtre plus grande n'apporte rien entre 96 et 144 k.

## 0 bis. Mise à jour, 14:30 UTC : ce que nos parties disent vraiment (E117 à E119)
Cette section **remplace** les sections 3, 5 et 6 là où elles divergent. Mesures corrigées (recoupées avec les 109 niveaux officiels ; un premier comptage donnait une chute après vidange trop forte).

- **Effort medium : mort aussi sur Intel** (×0,957 ; apparié ×0,969, plus court dans 48/100). xhigh reste.
- **Étalonnage :** sur les mêmes requêtes et graines, ThinkingCap fait ×0,70 jeton par appel, et F6 a fait ×0,69 de score.
- **Il n'y a pas de stagnation.** En régime de concours (2 h, 25 jeux) : 63,6 échanges par partie, 4,4 niveaux, 6,9 % de chance de franchir par échange. Cette chance est plate : 25, 39, 25, 30, 28, 31, 20 % par tranche de 5 échanges. C'est le budget qui arrête les parties. **R2 est abandonnée.**
- **Une vidange coûte peu :** rapport 0,82 à ancienneté égale pendant 5 échanges, soit 4 à 5 % des franchissements perdus. Le résumé coûterait ~5 % de jetons : **R1 a un bilan proche de zéro.** Elle reste au banc parce que le plan factoriel la mesure sans passe de plus.
- **R3 réduite à `ARC3_YIELD_RESUME_PROMPT=state_only`.** Franzen note que le mode court se dégrade sans images. La vidange à 40 k aggraverait les pertes ci-dessus.
- **Le levier dominant reste le débit**, donc F7. Dernier levier de débit jamais mesuré : la **température**. Plus elle baisse, plus le brouillon MTP est accepté, sans mémoire en plus (pré-vol E118, `freud-arc-colab-preflight_temp.ipynb`).
- **Piège corrigé dans F7 :** le moteur plafonne le cache sans erreur à sa valeur profilée. À la fraction 0,96, F7 aurait eu ~1,43 M jetons au lieu de 1,6 M, et la sauvegarde de 8 min ne l'aurait pas vu. **Fraction 0,97** (E119).

**Banc du 31/10 :** plan factoriel 2³ sur R1, R3 et la température (8 passes de 2 h, ~20 h de quota, ~10 h de temps réel). Chaque effet compare 4 passes à 4.

## 1. Pré-vol sur ThinkingCap : les trois leviers « moteur » tombent (E115)
Règles écrites avant tout résultat ; `resultats_kaggle/colab_preflight_tc`.

| Levier | Mesure | Règle | Décision |
|---|---|---|---|
| Effort « medium » | ×0,91 des jetons par appel en moyenne, mais **×1,03 apparié exemple par exemple** (plus court dans 50/100) | ≤ ×0,80 | **abandonné** : ThinkingCap pense déjà court, xhigh reste |
| FP8 en ligne (MXFP8) | +3,93 Go libres, mais **NLL +0,0132 nat (+2,0 % ; appels d'outil +4,4 %)** et **−19 % de débit par requête** | NLL ≤ +0,01 | **écarté** |
| Seuil d'acceptation 0,9 | acceptation +2,3 % à 10 requêtes (avec le FP8 en ligne), −7 % à 1 requête | ≥ +3 % | **non retenu** |
| ThinkingCap × drafter | acceptation à 1 requête **3,31 contre 3,016 pour Intel (×1,10)** ; 2,63-2,72 à 10 requêtes | alerte si < ×0,9 | **pas d'alerte** |

**F7 ne change pas.** À vérifier à sa sauvegarde : le cache réellement alloué. Au réglage de S8 (10 places), il était plafonné à 1 516 928 jetons pour 1,6 M demandés ; F7 a 16 places.

## 2. Ce que montrent vraiment les sources

| Source | Modèle | Jeux | Score | Mécanismes clés | Ablations |
|---|---|---|---|---|---|
| **AVO** (blog NVIDIA) | Claude Opus 5, fermé, par API ; GPT-5.6 Sol sur un sous-ensemble | 25 publics, 183 niveaux | **100 RHAE**, 6 624 actions | une boucle d'agent unique ; **mémoire persistante** (implémentations, résultats, raisonnement accumulé) ; **superviseur** qui détecte la stagnation et réoriente ; grille texte 64×64 exacte, sans image | aucune ; « la contribution de la mémoire n'est pas isolée » |
| **Prime Agent** (arXiv 2608.23552, code ouvert) | non précisé pour ARC | publics | **30 → 95,5 % RHAE** (Best@1) | REPL Python persistant ; sous-agents récursifs ; **compaction qui garde les originaux récupérables** ; « Continual Harness » (mémoires, compétences, consignes) | aucune pour ARC ; « ne prouve pas un effet causal du harnais » |
| **Continual Harness** (arXiv 2605.09998) | Gemini 3 Pro / Flash / Flash-Lite ; Gemma-4 | Pokémon (pas ARC) | comble la majorité de l'écart au harnais expert | auto-raffinement périodique ; « l'essentiel du gain vient de la **bibliothèque de compétences** » | **les gains exigent un modèle capable** : Flash-Lite 13-33 % contre 20 % au harnais minimal ; Qwen3.5 27B/35B « ne sortent pas de la zone de départ » |
| **VISTA** (cité par NVIDIA) | Opus 5 xhigh ; Sol | 25 publics | 100 et 98,3 | images 512² ; mémoire visuelle sans perte ; **notes de jeu** (GUIDE.md entre niveaux, WORKING.md par niveau) ; **reprise dans un contexte neuf** près de la limite | aucune ; « les modèles ont pu voir les jeux publics à l'entraînement » |
| **Tycho** (arXiv 2607.28287, code ouvert) | Opus 4.8 / 5 ; Sol | 25 publics | 88,5 → 100 | **modèles du monde programmatiques** (hypothèses exécutables), construits à la demande | entre politiques de délégation |
| **NVIDIA RTX** (blog) | llama.cpp / Ollama sur PC | — | +30-35 % de décodage MoE | échantillonnage GPU, graphes CUDA, flash attention, NVFP4 des poids | — |

**Trois leçons.**

1. **Tous les 95-100 % portent sur les 25 jeux publics, avec des modèles fermés de pointe.** Le harnais minimal officiel donne à ces mêmes modèles 13 à 30. Le harnais multiplie donc par 3 à 7, mais sur des modèles très capables. Continual Harness montre que ce multiplicateur fond, ou devient négatif, sur un modèle faible.
2. **Le dénominateur commun est une mémoire qui survit à la limite du contexte** :
   - AVO : mémoire persistante ;
   - Prime : compaction ;
   - VISTA : notes et reprise ;
   - Tycho : historique structuré ;
   - Continual : mémoire et compétences.

   **Franzen l'a déjà codée** (le résumé roulant), mais elle est éteinte dans son notebook public, et il n'en a publié aucune mesure de score.
3. **L'article d'accélération NVIDIA ne s'applique pas à notre moteur.** Il porte sur llama.cpp et Ollama. Ce qu'il apporte (échantillonnage GPU, graphes CUDA, flash attention), SGLang l'a déjà. Le NVFP4 des poids demanderait une autre quantification de ThinkingCap. Et le pré-vol vient de montrer qu'une précision réduite « gratuite » ne l'est pas : le FP8 en ligne coûte −19 % de débit et +2 % de NLL.

## 3. Nos mesures du jour (`analyse/redefinitions_franzen.py`, 75 parties locales du harnais de Franzen)
- **Le code ne fait que 10,3 % des jetons générés ; la réflexion, 89,7 %.**
- Les définitions de fonctions pèsent 3,4 % du généré, et les seules **redéfinitions 0,7 %** (595 sur 2 402 définitions ; médiane par partie 0,2 %). 64 seulement suivent une vidange de l'historique.
- **Conséquence :** la bibliothèque de compétences de Continual Harness, ou l'inventaire du REPL de Prime, ne peut gagner que ~3 % chez nous. Le coût par action est dans la réflexion, ce que ThinkingCap attaque déjà (F6, F7).
- On compte **146 vidanges de l'historique sur 75 parties (~2 par partie à 2 h)**, soit ~3-4 au concours (~190 k jetons générés par jeu). À chaque vidange, la moitié ancienne du contexte disparaît sans rien qui la remplace.

## 4. Si l'équipe AVO adaptait AVO à ce concours
Contraintes : hors ligne, Qwen3.8-Flash-Next (ThinkingCap), une carte, 9 h moins ~40 min, 110 jeux inconnus.

D'après leur billet : « l'agent sous-jacent reste le même ; seuls les outils et l'évaluation propres à l'environnement changent ». Leur boucle ressemble à celle de Franzen : observer, planifier, agir en Python, avec la réflexion conservée. Ce qu'ils ajouteraient, c'est :
1. une **mémoire qui survit au contexte** (→ R1) ;
2. un **superviseur de stagnation** (→ R2) ;
3. de **nombreuses variantes, mesurées puis retenues ou non** : 500 directions explorées, 40 retenues pour leurs noyaux. C'est notre banc, en petit.

Ils ne copieraient pas leur 100 % : il vient d'Opus 5, et Continual Harness avertit que la complexité nuit aux modèles moins capables. D'où la règle d'or : **peu de mécanismes, chacun mesuré seul.**

## 5. Règles testables (écrites avant tout résultat)

| # | Règle | Origine | Mise en œuvre | Coût estimé | Critère d'adoption pour F8 |
|---|---|---|---|---|---|
| **R1** | **Résumé roulant à la vidange** : le modèle écrit un résumé selon un calendrier (sans réflexion ni action), et la vidange s'arrête sur lui au lieu de couper à l'aveugle | AVO, Prime, VISTA, Continual ; Sonnet n° 17 point 11 | **déjà codée chez Franzen, seulement des variables** : `ARC3_SUMMARY_INTERVAL_TOKENS=40000`, `ARC3_DRAIN_STOP_AT_SUMMARIES=1`, `ARC3_HIDE_FOLLOWUP_SUMMARIES=1`, `ARC3_SUMMARY_TURN_CONTEXT=1` | ~8 résumés par jeu × ~1 700 jetons ≈ **+7 % de jetons générés** | niveaux ≥ témoin **+10 %** et score ≥ témoin, sur le même banc ; sinon écartée |
| **R2** | **Superviseur de stagnation** : après 40 appels sans niveau franchi, une seule ligne au message du tour suivant (« N appels sans progrès : énonce l'hypothèse la plus testée, puis teste-en une autre »), au plus une fois par tranche de 40 | AVO | à coder (~1-2 h + tests) ; déterministe, sans second modèle | ~20 jetons par déclenchement | parties à 0 niveau −2 au moins sans perte ailleurs, ou niveaux ≥ témoin +8 % ; sinon écartée (nos essais passés : le texte ajouté nuit) |
| **R3** | **Allègements de Sonnet** : reprises sans images ni consignes (`ARC3_YIELD_RESUME_PROMPT=state_only`, `ARC3_RESUME_PROMPT_IMAGES=0`) et vidange jusqu'à 40 k | Sonnet n° 17 (points 9 et 10) ; AVO (grille exacte plutôt qu'images) | variables | gain estimé +4 à +7 % | niveaux ≥ témoin −3 % et jetons par action −5 % au moins ; sinon écartée |

**Non retenues, et pourquoi :**
- **Bibliothèque de compétences ou inventaire du REPL** : plafond mesuré de ~3 % des jetons.
- **Harnais qui se réécrit lui-même** (Continual) : il nuit aux modèles moins capables, et le temps manque.
- **Grille texte seule** : le harnais donne déjà la segmentation et un accès ASCII, et VISTA la trouve moins économe en jetons.
- **Mémoire entre jeux** : les jeux sont indépendants, et la mémoire des niveaux résolus n'a rien montré (F2 24,62, F5 24,09).
- **Modèles du monde « à la Tycho »** : ce serait une refonte de la consigne, risquée à trois jours.

À noter pour l'efficacité : un appel qui joue 10 actions coûte **353 jetons par action, contre 2 852 pour un appel à 1 action** (E109). C'est le meilleur argument pour les séquences planifiées, mais il passe par la consigne.

## 6. Calendrier proposé
| Créneau | Action |
|---|---|
| **samedi 31/10, 00:00 UTC** (quota Kaggle de 30 h) | témoin FP8 + sauvegarde de F7 (18 jeux × 8 min, contrôles de SYNTHESE_N17) → **F7** soumise avec le « oui » |
| **samedi** | banc (25 jeux perturbés) : **témoin F7 contre R1, contre R3** (+ R2 si codé vendredi) |
| **dimanche 1/11** | **F8 = F7 + les règles adoptées** |
| **lundi 2/11** | F9 ; finales : une avec le NVFP4, une sans |
