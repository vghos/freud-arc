# FREUD-ARC — conception de l'agent

Notre ingénierie, appliquée à ARC-AGI-3. Les travaux des autres équipes servent de repères, pas de code.

## Le problème, vu comme un trader

Chaque action coûte, comme un frais de transaction. Le score d'un niveau vaut `min(actions humaines / actions de l'agent, 1)²`, pondéré par l'indice du niveau. Un niveau non résolu vaut 0.

- Doubler le nombre d'actions divise le score du niveau par quatre.
- Errer coûte la partie : le GAME_OVER tombe après 50 à 130 actions au hasard (sonde du 11/10).

**Conséquence.** On ne tâtonne pas quand on peut raisonner. On n'appelle pas le raisonneur, qui est cher en temps, quand le code peut faire le geste.

## Ce qui est mesuré, pas supposé

**Machine de la compétition** (sonde Kaggle du 12/10/2026, version 2) :

- GPU RTX PRO 6000 Blackwell : 98 Go, capacité 12.0 ;
- 48 cœurs, 185 Go de RAM ;
- Python 3.13, torch 2.11 (CUDA 12.8), transformers 5.16 ;
- aucun moteur d'inférence rapide installé (ni vLLM, ni sglang, ni flash-attn).

La soumission tourne sans internet. La machine RTX refuse même un notebook avec internet. Le moteur doit donc arriver en roues (wheels), produites sur une autre machine avec internet, puis attachées.

**Contraintes de la soumission** :

- 9 h pour ~110 jeux privés, soit environ 5 minutes par jeu si on les joue un par un ;
- en jouant N jeux de front avec un moteur à lots continus, chaque jeu dispose d'environ N × 5 minutes ;
- le moteur de jeu tourne à ~3 000 pas/s : il ne coûte rien, seul le raisonnement coûte.

**Nos agents sans raisonneur** (banc local, score officiel recalculé) :

| agent | score |
|---|---|
| hasard | ~0 % |
| explorateur systématique | 0,25 % (= StochasticGoose sur le classement officiel) |
| « monde » v1 (règles écrites à la main) | 0,02 % |

Les règles écrites à la main ne généralisent pas d'un jeu à l'autre. C'est pourquoi les meilleures équipes utilisent un LLM qui raisonne.

**La sonde des 25 jeux publics** :

- ACTION1-4 = haut, bas, gauche, droite ; le pas vaut la taille de l'avatar ;
- au clic, selon le jeu, de 0 à 100 % des objets réagissent.

## L'architecture : le « scientifique »

Une boucle par jeu. Chaque élément y a un rôle qu'il est seul à bien tenir.

1. **Perception (code, pas de LLM).** Objets, couleurs, tailles, boîtes, différences d'une image à l'autre, interface (compteurs), avatar et son pas. Le raisonneur reçoit une description compacte, jamais 4 096 cases brutes.
2. **Le raisonneur** (LLM ouvert, servi par vLLM). Il lit l'état décrit, l'historique des transitions (action → effet observé), ses hypothèses en cours et ce qui a franchi les niveaux précédents. Il répond en JSON :
   - les règles qu'il croit vraies, et le but ;
   - la PRÉDICTION de l'effet de son prochain geste ;
   - un plan court, ou une macro.
3. **Les macros, exécutées par le code.** Elles économisent à la fois des jetons et des actions :
   - `aller_a(objet)` : plus court chemin de l'avatar, murs appris ;
   - `cliquer(objet)` ;
   - `explorer()` : vers un état jamais vu (l'explorateur du banc) ;
   - `repeter(geste, n)`.
4. **La vérification.** La prédiction est confrontée à ce qui arrive vraiment. Un écart est signalé au tour suivant, en clair : « tu avais prédit X, il s'est passé Y ». C'est la discipline de nos protocoles : on écrit avant de mesurer, et on ne garde que ce que la mesure confirme.
5. **La mémoire par jeu.** Règles confirmées, couleur ou objet qui a fait gagner, avatar et son pas. Elle survit au passage de niveau, puisque le niveau suivant reprend souvent la même mécanique.
6. **Le budget.** Chaque jeu reçoit une enveloppe de jetons et d'actions. Le geste suivant compare son gain attendu à son coût, comme un ordre compare son edge aux frais.

**Parallélisme.** N jeux de front, un fil par jeu, toutes les requêtes servies en lots par un seul serveur vLLM. N se fixe par le banc de débit.

## Le raisonneur : choisi par la mesure

Modèles candidats, tous disponibles hors ligne sur Kaggle Models :

- **Qwen3-30B-A3B-Thinking-2507 (FP8)** : ~31 Go, 3 milliards de paramètres actifs. Rapide, donc beaucoup de jetons par jeu.
- **Qwen 3.8 27B (FP8)** : dense, plus récent, plus lent.

Le banc LLM mesure le débit total et le débit par flux à 1, 8, 16 et 32 flux, ainsi que le temps avant le premier jeton. On en déduit les jetons de raisonnement disponibles par jeu.

**Mesuré le 12/10/2026** (banc v2). Configuration :

- Qwen3-30B-A3B-Thinking-2507 en FP8, vLLM 0.31 ;
- DeepGEMM coupé : il exige nvcc ≥ 12.9, l'image a 12.8 ;
- noyaux CUTLASS pour les couches linéaires FP8, Triton pour le MoE, FlashAttention 2.

Le serveur démarre en 4,5 min : 85 s de chargement des poids, puis la compilation et les graphes CUDA. Le modèle occupe 29 Go, le cache KV 55 Go, soit 600 000 jetons ou ~18 requêtes de 32 000 jetons de front.

| flux | débit total | débit par flux | sortie par jeu (9 h, 80 % au LLM, 110 jeux) |
|---|---|---|---|
| 1 | 155 jetons/s | 155 | ~36 000 |
| 8 | 688 | 86 | ~162 000 |
| 16 | 1 080 | 68 | ~255 000 |
| 32 | 1 719 | 54 | ~405 000 |

(Invite de 3 800 jetons, 1 500 jetons de sortie par requête.)

**Décision.** Jouer 16 à 32 jeux de front. Chaque jeu dispose alors de dizaines d'appels de raisonnement de plusieurs milliers de jetons. Le temps n'est pas le verrou : la qualité du raisonnement l'est.

## Journal des essais (mesures, pas des impressions)

Banc : les 25 jeux publics, budget de 400 actions par jeu, score officiel recalculé.

| date | agent | score | lecture |
|---|---|---|---|
| 12/10 | explorateur seul (3 graines) | 0,26 % | la référence sans compréhension |
| 12/10 | **scientifique v1** : Qwen3-30B-A3B-*Thinking* FP8, 30 appels de 8 192 jetons | **0,07 %** | PIRE que l'explorateur seul (détail ci-dessous) |
| 12/10 | explorateur, interface retirée de l'empreinte (3 graines) | 0,33 % | sur ls20, la jauge rendait chaque état « neuf » |
| 12/10 | **enquêteur v2** : Qwen3-30B-A3B-*Instruct* FP8, registre des effets, plans de 20 pas | **0,08 %** | le raisonneur joue ~7 800 actions sur 10 000, en rafales aveugles (ACTION2 ×12 jusqu'au GAME_OVER), sur des hypothèses bien écrites mais inventées (« ondulations » sur tu93) ; il perd les niveaux que l'explorateur seul franchit |
| 12/10 | **explorateur v3** : catégories d'objets cliqués (inertes écartées), transfert de la victoire (3 graines) | **0,56 %** | +70 % ; vc33 0,57 → 4,58 %, r11l 4,5 → 6,6 % |
| 12/10 | explorateur v3 à 1 500 actions (3 graines) | 0,56 % | plus de niveaux (tu93 3, vc33 2), même score : un niveau franchi en 1 000 actions ne rapporte presque rien |
| 12/10 | v4 « recette » : rejouer au niveau suivant le plus court chemin gagnant (A/B, 3 graines) | 0,40 % | **négatif** : vc33 4,58 → 2,31 %, r11l 6,55 → 4,84 % ; rejouer un chemin qui ne s'applique pas coûte plus qu'il ne rapporte. Désactivée (FREUD_EXPLO_RECETTE=0) |
| 12/10 | v5 : un représentant de chaque catégorie EN TÊTE des cibles de clic | 0,51 % | plus de jeux touchés (12 contre 7 : lp85, sc25, tn36...), mais vc33 4,58 → 0,82 % et r11l 6,55 → 3,43 % |
| 12/10 | **v5c** : les 24 plus petits d'abord, PUIS un représentant de chaque catégorie absente (16 au plus) | **0,62 %** | meilleure version ; vc33 garde 4,58 %, lp85 1,86 %, tn36 3,44 % ; r11l recule (2,98 %). Sur ft09, les seules cases réactives sont des tuiles de 36 cases, jamais parmi les 24 plus petits objets |

**Banc des modèles (12/10, après les relectures externes).** La tâche : écrire `predict(grid, action, x, y)` à partir de transitions observées, puis la réparer une fois. Elle porte sur les 13 jeux de développement ; on la juge à l'image exacte sur 30 % de validation jamais montrée. Le témoin « identité » (« rien ne change ») fait 0,206.

| modèle | exact | F1 | réponses coupées | lecture |
|---|---|---|---|---|
| Qwen3-30B-A3B-Instruct-2507 | 0,172 → 0,223 | 0,24 | 6/26 | à peine au-dessus du témoin |
| **Qwen3.6-35B-A3B** (réflexion) | **0,328** | **0,42** | 13/26 | le seul qui bat nettement le témoin : sb26 +1,00, tn36 +0,64, sp80 +0,17 |
| Qwen3.8-27B (réflexion, 16 000 jetons) | 0,206 | 0,21 | **26/26** | ne livre jamais de code : il réfléchit au-delà de 16 000 jetons |
| Qwen3.6-27B | — | — | — | chemin du modèle introuvable sur le disque Kaggle, à corriger |

**Choix.** Qwen3.6-35B-A3B, réflexion coupée dans l'agent v3 : c'est la boucle des tours du REPL qui tient lieu de réflexion.

**Agent v3 (REPL), jeux de développement, 400 actions et 80 tours par jeu.** La métrique officielle a été corrigée le 12/10 : (h/a)² plafonné à 1,15. Sur cette métrique, l'explorateur v6 fait 0,55 % sur ces jeux.

| version | score | ce qui a changé | lecture |
|---|---|---|---|
| v3.0 | 0,00 % | REPL, act, check, plan, notes | il joue mais ne modélise pas : `predict` écrite dans 24 tours sur 1 040, `check` 2 fois. Piège du compteur sur tn36 : il prend la ligne-compteur pour l'effet de ses clics et dépense des dizaines d'actions à la « remplir » |
| v3.1 | ≈ 0,32 % | interface signalée dans chaque rapport, outils tolérants, rappel de méthode, 6 actions par tour | **premier niveau franchi par le raisonneur** (tn36, 19 actions, mieux que l'humain) ; `predict` 52, `check` 28, `plan` 83 ; mais 198 tours sur 1 000 sans code (monologues coupés) |
| v3.2 | — | `explore(n)` : le raisonneur confie des actions à l'explorateur v6 | vérifié en local : deux `explore(30)` franchissent deux niveaux de vc33 |
| v3.3 | 0 % | concision exigée, coordonnées robustes (plantage de lp85), plafond officiel | |
| v4.0 | 0,03 % | appel d'outils natif, réflexion, image, segmentation (principes du harnais public de Tufa, notre code) | la réflexion n'était ni lue (vLLM la rend dans `reasoning`, pas `reasoning_content`) ni renvoyée ; 4 jeux finis en « raisonneur muet » |
| **v4.1** | **0,60 %** | réflexion renvoyée (sonde : 413 → 894 jetons d'entrée, réinsérée), contexte en jetons, noms UP/CLICK(row, col), séquences, rapports par objets | 4 niveaux (lp85 3,19 %, tn36 4,11 %, sb26, s5i5). Qwen3.6-35B-A3B réfléchit 100-200 jetons par appel, joue une action par appel, n'écrit jamais `predict`/`check`/`plan` ; tn36 est franchi par essais de clics. Les budgets (200 appels, 400 actions) arrêtent les parties, pas le temps (appel médian 4 s) |

| **v4.2** | **1,89 %** | Qwen3.8-27B FP8 (dense), affichages relus (`segmentation()` en tableau, en-tête de `show()`) | 7 niveaux dans 6 jeux ; 0,78 fois les actions humaines par niveau franchi (médiane) ; 945 jetons de sortie et 43 s par appel, ~30 appels par jeu : toutes les parties s'arrêtent sur l'échéance |
| v4.2 | 0,61 % | Qwen3.6-27B (BF16 quantifié FP8 au chargement), le modèle du harnais de référence | 6 niveaux ; 1,93 fois les actions humaines ; il réfléchit peu (126 jetons par appel), joue beaucoup ; Qwen3.8 reste notre modèle |

| v4.3 + MTP | 2,08 % | registre des effets, gestes inutiles refusés, séquences coupées, conventions ; décodage spéculatif MTP (acceptation 77 %) | 7 niveaux, comme la v4.2 : 4 jeux mieux, 3 moins bien, 6 pareils, et pas les mêmes jeux. **La variance d'un essai à l'autre domine.** MTP : +21 % de débit à 13 requêtes (318 contre 262 jetons/s), appel médian 28 s au lieu de 43 s |

| v4.6b | 1,17 % | v4.3 + MTP + plafond de réflexion 3 000 jetons (triple aux deux premiers appels d'un niveau), réponse forcée ; drapeau de priorité du serveur | 7 niveaux (pareil) ; 3 jeux mieux, 3 moins bien ; efficacité en baisse (1,07 fois l'humain contre 0,83) ; **141 réponses forcées** (~11 par jeu) : le plafond est trop serré pour Qwen3.8. Écarté de la soumission malgré la règle (aucun niveau perdu, mais aucun bénéfice et une efficacité moindre). Le serveur accepte `--scheduling-policy priority`. Premières mesures fines : 29 % des gestes sans effet (ft09 : 130 clics sur 136), 35 gestes inutiles refusés sans coût |

| v4.6a | 4,58 % | v4.3 + MTP + modèle de l'avatar tenu par le code et `goto` | **10 niveaux** (contre 7) ; 0,68 fois l'humain. Mais `goto` n'a servi que 7 fois, dans 3 jeux qui n'ont rien gagné ; les gains viennent de jeux à clics (ft09 0 → 3 niveaux, lp85 2 → 3). **Lecture : la variance d'un essai à l'autre** (ft09 : 2, 0, 1, 3 niveaux selon les essais). `goto` entre dans la soumission (aucun dégât), sans gain démontré |

| **v4.8a** | **5,61 %** | v4.3 + MTP + **contexte en époques** (ajout seul ; rangement des notes demandé au modèle ; compaction par le code, 3 à 5 fois par jeu) | 10 niveaux (ft09 3, sb26 4). **L'effet mécanique est net** : réutilisation du cache du serveur 43 % → 77 %, prompt recalculé 1 823 → 781 jetons/s, génération 318 → 425 jetons/s (+34 %), soit +27 % de réflexion par jeu. La sonde confirme que le gabarit garde la réflexion passée (« GARDEE ») |

| v4.9g | 0,26 % | gpt-oss-120b (MXFP4, 5,1 B actifs), même harnais que v4.6a, plateau en texte | 2 niveaux (contre 10 pour Qwen3.8) ; beaucoup de réponses sans appel d'outil, 226 sorties d'outil en erreur sur 390 (cn04), boucles de gestes inutiles (1 926 refusés sur s5i5). **Écarté** : la famille Qwen3.8 reste la base |

| v4.9a | 1,78 % par passage | v4.8 + `goto` + garde d'inertie + ordonnanceur 16 places + priorité, **deux passages (26 parties)** | 6,5 niveaux par passage (contre 10). **Chaque jeu a eu deux fois moins de calcul** : une étape attendait sa place 346 s en moyenne, 19 à 44 appels par jeu (contre 25 à 83). À 16 parties actives, le cache du serveur sature : réutilisation 77 % → 64 %, génération 425 → 340 jetons/s. **Leçon pour la soumission : pas plus de jeux actifs que le cache n'en tient (~12 avec Qwen3.8-27B sur vLLM)** ; le calcul par jeu fait le score |

| **v5.0** | **22,03 %** | **notre harnais v4.9 (époques, `goto`, garde-fous, registre) sur Qwen3.8-Flash-Next W4A16 + moteur SGLang public réglé pour sm120** (MTP 3 pas, KV FP8, contexte 136 k) ; notre lanceur ; image Docker épinglée (roues Python 3.12 ; piège : le dossier du pilote NVIDIA hors du chemin des bibliothèques) | **28 niveaux** (contre 10) : ft09 6/6 (jeu gagné, 113,6 %), lp85 6/8 (67,1 %), m0r0 4/6 (54,8 %), cn04 2, dc22 2, lf52 2, tn36 2 ; seuls g50t et ls20 à 0. 0,57 fois l'humain par niveau franchi. 48 à 134 appels par jeu (17 s médians), 1 à 2 compactions par jeu. Serveur prêt en 1 086 s |

| v5.1 | 7,38 % (officiel) | v5.0 + image agrandie (10 px par case) + image des différences + plans proposés + compaction rare (fenêtre 120 000, seuils 0,85/0,92), **en lot** | 19 niveaux (contre 28). ft09 6 → 2 niveaux. **Explication principale : le débit.** Il y a eu 802 appels contre 1 154. Le serveur recalcule 29 000 jetons par appel contre 14 500, avec seulement 8 requêtes en cours (médiane) contre 12. Un contexte plus grand fait déborder le cache KV. Effet propre de chaque élément : non mesurable dans un lot |

| répétition v5 | 5,10 % sur les 13 jeux joués | configuration v5.0, **chaîne complète de soumission** : cadre officiel, serveur de jeux local en mode compétition, ordonnanceur 12 places, 40 min de jeu | La chaîne tient de bout en bout. 17 niveaux ; 1 072 appels en 2 630 s (0,41 appel/s contre 0,34 en v5.0 : plus de file d'attente au serveur) ; 146 recalculs de contextes entiers |

**Où part le temps (13/10 au soir, `kaggle/jeu_v5/temps.py` et `ratees.py`, sur les trois essais v5).**

- **Le recalcul.** 88 à 93 % des jetons pré-remplis viennent de 146 à 250 requêtes qui recalculent leur contexte entier (~78 000 jetons, seul le préfixe commun de 1 800 jetons étant repris). Le reste des requêtes (931 sur 1 195 en v5.0) ne recalcule que 384 jetons (médiane) : le cache marche quand il n'est pas plein.
- **Quand.** Ces recalculs surviennent quand le cache KV est plein (occupation médiane 0,86 à ces moments, contre 0,47 à 0,57 pour les requêtes incrémentales) ; en v5.0, ils se concentrent entre la 10e et la 30e minute, quand les contextes sont longs.
- **Pourquoi.** Notre estimation des jetons sous-comptait de 22 % (médiane estimé/réel 0,78). Une fenêtre de 98 304 « estimés » faisait ~126 000 jetons réels, et 12 à 13 contextes pareils ne tiennent pas dans les 795 000 jetons du cache. Le serveur évince, recalcule, évince : il ne génère que 57 à 67 % du temps.
- **La longue traîne.** En v5.0, un appel de 1 218 s n'a produit que 2 281 jetons : il attendait. Avec 13 parties pour 12 places du serveur, la politique « plus long préfixe d'abord » fait attendre la requête dont le cache a été évincé. En répétition (ordonnanceur, 12 places), plus de file d'attente : les appels longs sont de vraies réflexions longues (11 000 à 14 000 jetons).
- **Correctif v4.12** : rapport réel/estimé appris à chaque appel (la fenêtre se compte en jetons du serveur) ; `--gdn-mtp-cache-mode none` (rend ~2,7 Go au cache KV) ; rapport de cache par requête. Essais v52a (les deux) et v52b (le comptage seul).

**v52a — le correctif du cache, mesuré (13/10, 18 h 40).** Même banc que la répétition (cadre officiel, mode compétition, ordonnanceur 12 places, 13 jeux, 40 min), avec le comptage réel des jetons (v4.12) et `--gdn-mtp-cache-mode none`.

| | répétition | **v52a** |
|---|---|---|
| niveaux | 17 | **23** |
| score sur les 13 jeux | 5,10 % | **10,96 %** |
| appels | 1 072 | 1 341 |
| jetons générés | 1,34 M | **1,92 M (+43 %)** |
| temps de génération / débit médian | 67 % | **85 %** |
| jetons recalculés par appel | 9 586 | **2 459** |
| cache KV : capacité ; occupation max | 795 000 ; 0,99 | **1 011 264 ; 0,70** |
| appel le plus long | 623 s | 388 s |

**v52b** (comptage réel seul, GDN par défaut, cache 795 000) : **25 niveaux, 15,46 %**, 1,83 M jetons générés, 83 % du temps à générer, occupation max 0,91. Le comptage réel fait l'essentiel du gain ; le réglage GDN ajoute 5 % de génération et 27 % de cache, la marge qui permet plus de places. Écart de score v52a/v52b : du bruit (lp85 7 contre 5 niveaux).

Le rapport estimé/réel vaut maintenant 1,00 en médiane. Le réglage GDN rend 27 % de cache sans ralentir la génération (806 jetons/s, acceptation 2,65). Les 45 recalculs complets restants tombent pour 41 d'entre eux au premier appel d'une étape : une partie qui reprend sa place ne retrouve pas son état Mamba (réserve de 60 états, dont ~48 tenus par les 12 requêtes en cours), alors que le cache KV n'est plein qu'à 0,42.

**Vague 2 — 20 places contre 12 (13/10 au soir, banc de 26 parties : 2 passages des 13 jeux, 50 min).** Les deux bras ont le comptage réel, le réglage GDN, l'ordonnanceur « gain » avec budget de cache, et les relations de forme et effets à distance. Les animations, elles, étaient **inactives** : l'option était lue à l'import du harnais, avant que le joueur ne la pose (corrigé en v4.18).

| | v53a : 20 places, fenêtre 64 000, 110 états Mamba | v53b : 12 places, 98 000, 90 états |
|---|---|---|
| niveaux | 46 (1,77 par partie) | 48 (1,85 par partie) |
| score officiel | 15,29 % | 16,02 % |
| appels ; jetons générés | 2 216 ; **2,98 M** | 1 885 ; 2,49 M |
| génération (médiane) ; requêtes de front | **951 jetons/s** ; 16 | 842 ; 12 |
| jetons recalculés par appel | 1 453 | 1 355 |
| chargement des poids (16 fils) | 1 417 s | 1 075 s (857 s avec 4 fils en v5.0) |

- **20 places donnent 20 % de génération en plus**, à niveaux égaux sur ce banc ; à 110 jeux, c'est le débit qui compte.
- **L'ordonnanceur « gain » affame les jeux lents à démarrer.** En v53b, lf52 et wa30 n'ont reçu que 14 appels (une étape) dans les deux passages, et lp85 jusqu'à 161. Le premier niveau de ces jeux en demandait 22 à 38 dans les essais précédents. D'où « gain40 » : 40 appels garantis à chaque jeu, puis le gain attendu (simulation : 39,0 % contre 38,6 %).
- **sb26 à 4 et 8 niveaux en v53b** (1 dans les cinq essais précédents) : ce n'est pas un effet des animations, qui étaient inactives, et v53a, avec les mêmes aides, fait 1 et 1. C'est l'ordonnanceur qui lui a donné 127 à 138 appels, et le hasard.
- **16 fils de lecture ralentissent le chargement** : on revient à 4.

**Vague 3 — les animations, avec et sans (13/10 au soir).** Les six jeux de développement où les animations sont fréquentes, trois parties chacun, 25 min, configuration de la soumission (20 places, fenêtre 64 000, gain40, relations de forme et effets à distance dans les deux bras).

| jeu | animations décrites (v54a) | sans (v54b) |
|---|---|---|
| ft09 | 4, 2, 6 | 0, 4, 3 |
| sp80 | 1, 0, 1 | 0, 0, 0 |
| tn36 | 1, 1, 2 | 2, 0, 0 |
| lf52 | 1, 1, 1 | 1, 1, 0 |
| sb26 | 1, 1, 1 | 1, 1, 1 |
| g50t | 1, 0, 0 | 1, 0, 0 |
| **total** | **25 niveaux, 10,40 %** | **15 niveaux, 5,40 %** |

- **+67 % de niveaux, en moins d'actions** (1 535 contre 2 184), à débit égal (1,49 contre 1,55 M jetons générés).
- **Aucun jeu ne recule.** Par jeu : 4 progrès, 2 égalités (test du signe : p = 1/16, unilatéral). sp80 et tn36, diagnostiqués à la main, progressent.
- **g50t franchit son premier niveau** dans une partie de chaque bras : les effets à distance, actifs dans les deux, y sont peut-être pour quelque chose.
- **Décision : les animations entrent dans la soumission du 14/10.**

**Soumission du 14/10** (version 3 de cakpovital/freud-arc-soumission, code ddb8e90) : 20 places, fenêtre 64 000 en jetons réels, GDN none, 110 états Mamba, 4 fils de lecture, ordonnanceur gain40 avec budget de cache, relations de forme, effets à distance, animations. Envoi programmé à 02 h 03 (Planificateur de tâches Windows, ).

**v55 — la configuration de la soumission, validée sur les 25 jeux (14/10, 0 h 07 → 1 h 25).** Chaîne officielle (cadre, mode compétition, vrai modèle), configuration exacte de la version 3 du notebook de soumission, 25 parties pour 20 places, 50 min de jeu. Critères écrits avant le résultat :

| critère | exigé | mesuré |
|---|---|---|
| aucune panne ; chaque partie reçoit ses 40 appels garantis | oui | **0 erreur ; 42 appels au minimum** |
| jeux de développement | ≥ 1,4 niveau par jeu | **1,46** (19 niveaux, 9,99 %) |
| jeux de contrôle | mesurés | **2,17 niveaux par jeu** (26 niveaux, 14,86 %) |

**Les jeux de contrôle, jamais utilisés pour décider, font MIEUX que les jeux de développement.** Nos aides ne sont donc pas surajustées à nos jeux de développement, qui sont plutôt les plus durs du banc. Le rapport ~0,3 entre classement et local ne vient pas de là : les jeux cachés sont plus durs, ou l'échelle de 110 jeux coûte. Total : 45 niveaux, 12,33 % ; génération à 88 % du débit, 985 jetons/s en médiane à 17 requêtes de front.

Soumission de la version 3 programmée à 02 h 03 (00 h 03 UTC, ouverture du créneau du 14/10).

**v56 — résultat (14/10, 9 h 35) : critère NON tenu, et mon hypothèse principale est réfutée.**

- **Par jeu** (mêmes 25 jeux, chaîne officielle) : v56 fait mieux que v55 sur 6 jeux, moins bien sur 7, autant sur 12 (test du signe p = 1,00). Total identique : 45 niveaux (11,78 % contre 12,33 %), avec 45 min de jeu au lieu de 50. **Le paquet comportemental n'entre pas dans la soumission.**
- **Les fonctions conservées n'ont rien changé à ce qu'elles visaient** : ~20 appels par niveau franchi en v55, **19,5** en v56. Le modèle écrit des fonctions (339 appels en définissent une) mais ne s'en sert pas pour aller plus vite. L'efficacité de la solution publique ne venait donc pas de là.
- **La préchauffe, elle, est un gain net** : chargement du modèle **1 239 s → 387 s** (−14 min). Effet purement d'infrastructure, sans effet sur le comportement : +14 min de jeu par soumission, ~20 % de quota GPU économisé par essai. Retenue.

**La vraie différence avec la solution publique : la structure des appels, pas leur nombre de jetons.**

| | Franzen | nous (v55) |
|---|---|---|
| appels au modèle | 574 | 2 141 |
| actions jouées par appel | **3,78** | 1,20 |
| jetons par appel | 3 124 | 1 355 |
| **appels qui ne jouent aucune action** | **14 %** | **60 %** |

Notre modèle regarde, regarde, puis joue un coup : séries d'inspection de 2 appels en médiane, jusqu'à 28. Ses appels d'inspection lisent la **grille brute** `G()` (562 fois), impriment (1 129), segmentent (168), relisent l'historique (141). Le harnais public a fait le choix inverse : « la grille numérique brute n'est volontairement pas exposée ; la segmentation est la vue principale » et « chaque tour est un cycle observer-planifier-agir ». Chaque appel coûte un aller-retour complet (10 à 13 s) : trois appels pour un coup, c'est trois fois la latence.

**Hypothèses pour samedi (quota épuisé d'ici là)** : (1) un appel = observer + décider + agir, dans la consigne et par un rappel non bloquant après deux appels sans action ; (2) restreindre l'accès à la grille brute au profit de la segmentation. À mesurer sur le chiffre qu'elles visent — appels par niveau franchi et part d'appels sans action — avant le score.

**Soumission n° 3 (57160608) : 0,00 au classement. Cause trouvée, reproduite en local, corrigée (v4.23, 14/10 matin).**

- **Le symptôme.** Statut COMPLETE, score public 0,00, et la note est tombée avant 07 h 39 UTC pour un envoi à 00 h 11 : la relance s'est arrêtée bien avant notre échéance de 8,4 h. La même configuration faisait 12,33 % en répétition.
- **La cause.** La passerelle de compétition (`arc_agi` : `Arcade.listen_and_serve` avec un crochet `on_scorecard_close`, celui qui enregistre les résultats) passe chaque minute sur ses feuilles de score et **ferme toute feuille restée 15 min sans action** (`STALE_MINUTES`). La fermeture enregistre les résultats en l'état et détruit les environnements des jeux. Or le cadre officiel ouvre la feuille et remet les ~110 jeux à zéro dès son démarrage, vers 60 s ; notre serveur du modèle mettait ~25 min à répondre (1 486 s en v55). La feuille était close, à zéro niveau, avant notre premier geste, et tout ce qui a été joué ensuite est tombé dans le vide (« 400 … game not found »). La solution publique l'écrit en toutes lettres : *« Kaggle requires an action within 15 minutes of the run starting… a slow load spends the whole allowance before a single action is issued and the submission scores zero »*. La v4.6 (0,89) passait parce que son modèle chargeait en 5 à 8 min.
- **Pourquoi nos répétitions ne l'ont pas vu — deux angles morts empilés.** (1) En répétition, le notebook attendait le modèle *avant* de lancer le cadre : la chronologie n'était pas celle de la soumission. (2) Notre serveur de jeux local (`create_app` puis `app.run`) **n'a pas la boucle de fermeture** : elle ne démarre que dans `listen_and_serve` avec le crochet. Même dans le bon ordre, la répétition aurait passé. Leçon : une répétition doit suivre le chemin de code exact de la soumission, face à une passerelle fidèle ; chaque branche `if REPETITION` est un angle mort, et le verdict doit être ce que la passerelle enregistre, pas ce que notre cadre affiche.
- **Le correctif (v4.23).** Pendant l'attente du modèle, le fil qui interroge le serveur fait un RESET sur son propre jeu toutes les 180 s (geste de veille). Le verdict « serveur absent » à 45 min, partagé par tous les jeux, est supprimé : on attend jusqu'à l'échéance (il aurait envoyé toute la soumission à l'explorateur pour un chargement un peu lent). La préchauffe (v4.22, 387 s au lieu de 1 239 s de chargement) réduit l'attente à ~10 min, et la veille la rend sans danger quelle que soit sa durée.
- **La preuve, sans GPU** (`analyse/test_veille_passerelle.py`, test permanent). Il utilise la passerelle locale fidèle (`kaggle/soumission/passerelle_locale.py`), avec fermeture après 1 min et un faux serveur du modèle prêt à 150 s. Le cadre officiel démarre tout de suite, avec notre adaptateur, et ls20 rejoue sa partie gagnante. **Sans veille** : la feuille est fermée pour inactivité et ls20 enregistre 0 niveau, alors que l'agent a joué ses 14 gestes : **le 0,00 est reproduit**. **Avec veille** : 7 gestes de veille, aucune fermeture, **niveau 1 de ls20 enregistré** (score de niveau plein). La veille coûte **+1 action par geste** au niveau 1 d'un seul jeu, celui du fil qui interroge le serveur (~3 actions avec la préchauffe). **Correction du 14/10 après-midi** : j'avais écrit qu'elle ne coûtait rien. Le code de la passerelle dit l'inverse. En mode compétition, un RESET joué avant toute action du niveau n'est pas exécuté, mais `update_scorecard` compte quand même un reset, et `inc_reset_count` fait `resets += 1` et `actions += 1`. Effet probablement nul : le score d'un niveau franchi plafonne sous 0,93 fois les actions humaines.
- **Conséquence pour les mesures.** Le rapport « classement ≈ 0,3 × local » ne reposait que sur l'explorateur et la v4.6 : notre chaîne v5 n'a encore **jamais** été mesurée sur les jeux cachés. La première soumission v5 qui passe sera notre premier vrai point.

**Pourquoi 60 % de nos appels ne jouent rien — classement par cause (14/10, `analyse/appels_sans_action.py`).**

| classe d'appel (v55, 2 116 appels) | part des appels | part du temps |
|---|---|---|
| joue au moins une action | 40 % | 41 % |
| inspection pure (G, print, segmentation, show, H) | 39 % | 33 % |
| définit une fonction sans jouer | 12 % | 15 % |
| erreur Python | 6 % | 7 % |
| geste refusé ou sans effet | 1 % | 1 % |

v56 donne le même profil. Le garde-fou n'est pas en cause (1 %). Près de la moitié des erreurs (256 sur v55 + v56) viennent de **notre** interface : `o.color` sur un objet de segmentation (45), `act("CLICK:33,21")` (36), `seg[0]` ou `seg[14:36]` (30), `inspect.getsource` sur une fonction tapée dans le REPL (10). Et notre consigne disait « Thinking and Python are free: use them a lot » : faux pour l'horloge, chaque appel coûte ~25 s d'un temps partagé par ~110 jeux. Un tour de la solution publique montre l'autre structure : un seul programme enchaîne `action(['SPACE'])` → `selected()` → `action(['RIGHT']*7)` → `r['level_completed']` → `snap()`. Leur `action()` rend un dictionnaire ; notre `act()` rendait un texte fait pour être lu, qui appelait un appel de plus pour décider.

Préparé, coupé par défaut, testé sans GPU :
- **v4.24, interface tolérante** (`FREUD_TOLERANT`) : objets lisibles par attribut, `seg[i]` et `seg[a:b]` indexent les objets, clics écrits en texte (ligne puis colonne, ou par noms), code de chaque tour inscrit dans `linecache` (`getsource` marche, les tracebacks montrent la ligne fautive). Test : 10/10.
- **v4.25, un appel = observer + décider + agir** (`FREUD_UN_APPEL`) : la consigne dit l'horloge et le cycle ; un rappel non bloquant s'ajoute à la sortie de l'outil dès le 2e appel de suite sans action (remis à zéro par une action ou un niveau franchi) ; `act()` rend un rapport qui reste un texte mais porte `.played`, `.changed`, `.level_completed`, `.game_over`, `.level`. Test : 12/12.

**Protocole v57, écrit avant le calcul (samedi 17/10, au retour du quota).** Deux répétitions de front, `rep-v57a` (témoin : configuration v55) et `rep-v57b` (v57a + v4.24 + v4.25), 25 jeux, 50 min de jeu comptées à partir du moment où le modèle répond. Elles suivent la chronologie exacte de la soumission, face à la passerelle fidèle réglée **plus sévère que Kaggle** (fermeture après 8 min sans action, au lieu de 15). Le code vient d'un jeu de données à part (`freud-arc-code-dev`), pour qu'aucune publication d'essai ne touche une soumission en cours.
1. **Infrastructure (les deux bras)** : la passerelle enregistre une feuille fermée par le cadre, et non pour inactivité, avec au moins un geste de veille au journal. Sinon v4.23 n'est pas validé sur GPU et rien d'autre ne compte.
2. **Processus (B contre A)** : la part d'appels sans action baisse d'au moins 15 points, et les appels par niveau franchi baissent. C'est ce que vise B ; si ça ne bouge pas, l'hypothèse est réfutée quel que soit le score.
3. **Résultat** : niveaux par jeu, B contre A, test du signe sur les jeux qui diffèrent ; total de niveaux. B entre dans la soumission si (2) est tenu et que B n'est pas moins bon en total. Le détail développement / contrôle est rapporté à part.

**Résultats v57 et v58b (Colab G4, 14/10).** Montage : passerelle fermant après 8 min sans action, modèle chargé une fois, cache vidé entre deux bras, 50 min de jeu par bras. Résultats : `resultats_colab/bras_3/`.
- *Infrastructure* : dans les trois bras, la feuille est fermée par le cadre, jamais pour inactivité. Aucun geste de veille, car le serveur était déjà prêt au départ de chaque bras. La veille reste validée par le test local et le test de charge.
- *Fidélité* : v57a, la configuration v55, franchit 47 niveaux, contre 45 pour v55 sur Kaggle. Colab, en Python 3.13, reproduit donc Kaggle.
- **v57b (interface tolérante + un appel) : rejeté selon la règle.**
  - *Processus* : les appels sans action baissent de 11 points (il en fallait 15). Les appels par niveau franchi baissent bien (médiane 17 contre 23).
  - *Résultat* : 44 niveaux contre 47 ; mieux sur 5 jeux, moins bien sur 7 (p = 0,77).
  - *Mécanisme* : un appel fait plus (1,95 action contre 1,35) mais dure plus (médiane 18,7 s contre 13,4 ; 1 789 jetons de sortie contre 1 295). Il y a donc 29 % d'appels en moins dans le même temps, pour autant d'actions au total (3 220 contre 3 126) et pas plus de niveaux.
- **v58b (image ×10, image de différence, image de la mort) : exploratoire, aucune règle n'avait été écrite avant.**
  - *Résultat* : 49 niveaux contre 47 ; mieux sur 8 jeux, moins bien sur 5 (p = 0,58). C'est dans le bruit.
  - *Débit* : 14 % d'appels en moins (1 988 contre 2 323 ; durée moyenne +9 %), et 41 appels par niveau contre 49.
  - Signal favorable, non établi.
- *Non faits* : le second témoin v58a et le banc B. La connexion de l'utilisateur a coupé la session Colab pendant v58a.
- *Leçon* : un bras de 50 min ne départage pas des effets de 5 à 10 %.
- *Piste* : le **débit** (appels par heure) se mesure sans ce bruit. Selon l'analyse de survie, la chance par appel est à peu près constante jusqu'à 40-60 appels. Les niveaux devraient donc suivre le nombre d'appels, à productivité par appel égale. Hypothèse à vérifier.

**Diagnostic du 15/10 : où nous perdons face à la solution publique (mêmes 25 jeux, 50 min).**
- *Score officiel des feuilles* : v58b **15,35** ; v57a 9,54 ; v57b 8,70 ; v55 sur Kaggle 12,33 ; la solution publique 15,88. v58b gagne en **profondeur** : 8 niveaux de rang 4 ou plus, contre 4 pour v57a. Il le fait avec moins d'actions (2 937 contre 3 153). C'est un seul essai, et les deux témoins identiques (v55, v57a) s'écartent déjà de ±25 % : à confirmer (v58a, puis une soumission).
- *Productivité par appel* : la solution publique fait 1 114 appels pour 54 niveaux, soit 21 appels par niveau. Nous en faisons 2 323 pour 47, soit 49 par niveau.
- *Appels par niveau franchi, selon le rang du niveau (médianes)* :
  - solution publique : 14, puis 9, 10, 9 ;
  - v57a : 26, puis 17, 28, 53 ;
  - v58b : 15, puis 18, 14, 22.

  Chez eux, les niveaux suivants coûtent moins cher. Chez nous, non.
- *Sur les mêmes jeux* (les deux vont au moins au niveau 3), la solution publique reste entre 6 et 19 appels par niveau. v57a dérape au-delà de 50 : ar25 n3 54, re86 n3 52, lp85 n4 58, vc33 n4 53. v58b reste sous 34.
- *Ce qui distingue nos dérapages (au moins 40 appels) des niveaux rapides (15 au plus)* :

  | | dérapages | niveaux rapides |
  |---|---|---|
  | appels sans action | 58 % | 48 % |
  | compactions par niveau | 2,1 | 0,2 |
  | contexte moyen | 25 k jetons | 19 k |
  | actions par appel | 1,54 | 1,94 |

  Même nos niveaux rapides restent à 48 % d'appels sans action, contre 14 % pour la solution publique.
- *Leur architecture* (transcripts lus, code non repris) : **chaque tour repart d'un contexte neuf**. Il contient la consigne, les fonctions retenues, un résumé de ce qui vient de se passer, l'image courante et l'image de différence. La connaissance vit dans le code Python, pas dans la conversation. Chaque tour finit par une action. Chez nous, la conversation s'allonge à l'intérieur d'un niveau puis se compacte, et le modèle réinspecte.
- *Hypothèse H1* : un mode « tour sans état », conçu avec nos outils (REPL, `act()`, fonctions conservées, carnet, images v58b), réduirait les appels sans action et rendrait les niveaux suivants moins chers.
- *Mesure* : la soumission quotidienne, gratuite en quota, donne 55 jeux cachés × 8 h, soit ~200 niveaux par passe contre ~47 sur notre banc. C'est notre instrument le plus précis pour comparer deux configurations.

**S2 = v58b (go de l'utilisateur, 15/10).**
- *Notebook* : version 5 de `freud-arc-soumission`. C'est S1 avec 4 réglages en plus (image ×10, image de différence, image de la mort, bac à sable) et le code `freud-arc-code-dev` 686eede.
- *Vérifications* : répétition locale passée (`analyse/test_repetition_s2.py` : 7 gestes de veille, aucune fermeture, niveau 1 de ls20 enregistré) ; version 5 en statut COMPLETE.
- *Envoi* : tâche planifiée le 16/10 à 02 h 03.
- Rien ne doit être publié dans `freud-arc-code-dev` avant la fin de la relance de S2.

**Feuille de route vers 70-80 (15/10, consigne de l'utilisateur : la solution publique est une base, pas un plafond ; itérer sans relâche).**
- *Ce que vise ce chiffre* : 70 à 80, c'est dépasser la tête du classement (68,9 le 13/10). Il faudrait un agent environ 2,5 fois plus productif que la solution publique (28-31).
- *Les multiplicateurs que nos mesures désignent, par ordre de priorité* :
  1. **Productivité par appel, ×2 visé** (49 appels par niveau → ~21) : H1, l'étape sans état, en essai.
  2. **Débit, ×1,3 à 1,5** : avec H1, les contextes sont environ 3 fois plus courts. Le cache tient alors plus de requêtes de front : 20 → 28-32 places, avec les états Mamba en conséquence.
  3. **Transfert entre niveaux** : un solveur écrit au niveau n est essayé d'abord au niveau n+1. Nos niveaux suivants doivent coûter moins cher, comme chez la solution publique (14 → 9 appels).
  4. **Perception** (v58b) : acquis sur le banc (15,35 contre ~11), à confirmer au classement avec S2.
  5. **Diversification quand un niveau bloque** (au-delà de 40 appels) : une étape neuve qui impose d'autres hypothèses de but au lieu de s'acharner.
- *Moteur d'itération* :
  - chaque piste a un protocole écrit avant l'essai ;
  - les gagnantes vont à la soumission quotidienne (gratuite, ~200 niveaux par passe, notre mesure la plus précise) ;
  - le quota Kaggle (gratuit) porte les bras ;
  - Colab, payé par l'utilisateur, est réservé aux tests décisifs, et chaque session libère sa machine à la fin.

**H1, résultat (Colab, 15/10, nuit) : REJETÉ selon la règle.** Bras v59 = v58b + étape sans état + fonctions annoncées ; code `freud-arc-code-h1`. Résultats : `resultats_colab/bras_4/`.
- *Résultat* : 21 niveaux contre 49 (critère : au moins 42) ; score 3,81 contre 15,35. Moins bien sur 16 jeux, mieux sur aucun.
- *Processus* : appels sans action −4 points (il en fallait 15). Médiane des appels par niveau franchi : 8, critère tenu, mais sur deux fois moins de niveaux.
- *Mécanisme mesuré* :
  - le contexte par appel tombe bien de 24 000 à 9 000 jetons ;
  - mais le modèle écrit 3 227 jetons par appel au lieu de 1 445, et un appel dure 44 s en médiane au lieu de 14 ;
  - il fait donc 1 036 appels au lieu de ~2 000, pour 49 appels par niveau, sans gain.
- *Ce que fait le modèle* : le **1er appel de chaque étape neuve** produit **4 549 jetons** en médiane ; les suivants, ~850. Il « reprend ses repères » (« Let me get my bearings… Wait — my model says… »), relit son résumé et en démêle les contradictions. 55 % des étapes jouent dès le 1er appel ; 17 % des appels écrivent dans les notes, 28 % définissent une fonction.
- *Leçon* : avec le cache de préfixe, la conversation continue est **bon marché** ; **reconstruire** une compréhension à partir d'un résumé coûte plus cher. La solution publique repart bien de zéro à chaque tour, mais avec un contexte riche de ~24 000 jetons (guide, historique interrogeable en Python, fonctions retenues) et environ 1 600 jetons écrits par appel. Ce n'est pas l'absence d'état qui la rend efficace.
- *Second témoin v58a* (réglages de v57a) : 48 niveaux, score 13,15. v57a et v58a, identiques, font 47 et 48 niveaux, mais **9,54 et 13,15** en score : le score d'un essai de 50 min varie de ±20 % au moins, à niveaux égaux. **L'avance de v58b (15,35) sur le banc n'est donc pas établie** : 49 niveaux contre 47 et 48. S2 la mesurera sur les jeux cachés.

**S1 au classement : 7,88 (soumission 57198766, 15/10).** C'est le premier point de mesure de la chaîne v5 sur les jeux cachés.
- *Facteur classement/local* : la même configuration fait ~11,7 sur notre banc (v55 12,33 ; v57a 9,54 ; v58a 13,15), d'où un facteur d'environ **0,67**. La solution publique est à ~1,9 (15,88 sur notre banc, 28 à 31,5 au classement).
- *Prévision enregistrée avant le score* : 4 à 30, centre 15 à 25. 7,88 est dans l'intervalle, sous le centre.
- *Ce que ça implique* : au classement, nous sommes à environ un quart de la solution publique, alors que nous en étions proches sur notre banc. **Notre banc nous surestime face à elle.**

**Hypothèse « échelle », protocole écrit avant l'essai (15/10, 11 h).**
- *L'hypothèse* : notre banc joue 25 jeux ; la compétition, **110 à la fois** sur les mêmes 20 places. Notre harnais tient une conversation par jeu (~24 000 jetons d'entrée par appel). Sur le banc, 93 % de ces jetons sont repris du cache (médiane : ~500 jetons recalculés par appel). À 110 jeux qui se relaient, les conversations seraient évincées du cache et recalculées en entier à chaque reprise, et le serveur recalculerait au lieu de générer. La solution publique repart d'un contexte neuf à chaque tour, avec un long début commun à tous les jeux, gardé une fois pour toutes : elle ne paierait pas ce prix. Le test de charge à 110 jeux (14/10) utilisait un faux modèle : ce coût n'a jamais été mesuré.
- *Essai e110* : S1 à l'identique (code 82dd904, réglages du notebook de soumission version 4), 110 jeux (les 25 publics et 85 copies renommées), le cadre joue tout ce que la passerelle propose (sans `--game`), 1 h 30 de jeu, passerelle à 8 min, Colab G4.
- *Mesures, comparées à v57a et v58a* (même configuration, 25 jeux) : appels par heure, part des jetons d'entrée reprise du cache, jetons recalculés par appel, durée d'un appel, niveaux franchis par jeu.
- *Décision* :
  - hypothèse **confirmée** si la part reprise du cache tombe sous 70 % **et** les appels par heure sous 75 % de ceux du banc. On repense alors la gestion du contexte pour l'échelle : fenêtre plus courte, admission selon la place dans le cache, ou début de contexte commun ;
  - hypothèse **réfutée** si le cache reste au moins à 85 % et les appels par heure au moins à 90 %. L'écart vient alors de la généralisation aux jeux cachés, et c'est elle qu'on attaque ;
  - entre les deux, on regarde le détail.

**S2 au classement : 5,86 (soumission 57248393, v58b), contre 7,88 pour S1.** Prévision enregistrée la veille : 6 à 11, avec « S2 à 7 ou moins : l'essoufflement domine ». C'est ce qui arrive. Trois points relient l'endurance au facteur classement/local :

| version | part des niveaux en 2e moitié des appels (banc) | facteur classement/local |
|---|---|---|
| solution publique | 50 % | ~1,9 |
| S1 (config v55 ; v57a, v58a) | 37-38 % | 0,67 |
| S2 (v58b) | 25 % | 0,38 |

**L'endurance est le levier.** Une part de 50 % pourrait rapprocher notre facteur de celui de la solution publique.

**Révision de la vague de samedi (16/10, 11 h, AVANT tout calcul).** La base des bras passe de v58b à la configuration de S1 (rep-v58a = v55 + bac à sable), la meilleure au classement. Les bras deviennent **l58a** (témoin d'endurance) et **l67a** (S1 + H6 + H7), 2 h chacun, avec le code h7. Les critères ne changent pas : au moins 40 % des niveaux en 2e moitié, au moins 10 % de niveaux de plus, sortie médiane d'au plus 2 000 jetons par appel. Les bras l58b et l67 (base v58b) sont abandonnés avant d'avoir tourné.

**S3, go conditionnel de l'utilisateur (16/10 : « oui go, ne gaspillons plus les soumissions »).** S3 est la **version 6** du notebook de soumission : S1 plus les réglages exacts du bras l67a (H6 + H7), code h7. Seules les clés attendues diffèrent de S1. Répétition locale passée (`analyse/test_repetition_s2.py --reglages`) ; version 6 en statut COMPLETE. L'envoi est décidé par `kaggle/decide_s3.py`, tâche « FREUD-ARC decision S3 », à partir du samedi 05 h 30, toutes les 30 min. Le script n'envoie que si les deux bras ont fini proprement et si l67a tient les trois critères ci-dessous contre l58a. Sinon, rien ne part, et la décision est consignée avec ses chiffres (`kaggle/soumission_v5/decision_s3.json`).

**H6 et H7 codés et testés (16/10) ; vague de samedi 17/10 (quota Kaggle), protocole écrit AVANT l'essai.**
- *H6 (v4.30, `FREUD_RELANCE=40`)* : après 40 appels sur un niveau sans le franchir, puis tous les 30, l'agent écrit un inventaire dans `notes['inventory']` : faits confirmés, essais ratés, 3 hypothèses, et le test le moins cher pour chacune. Puis la conversation repart à neuf sur ces notes. Test `analyse/test_relance.py` : relances aux appels 44, 72 et 104 ; compaction ensuite ; le contexte neuf porte l'inventaire.
- *H7 (v4.31)* :
  - `FREUD_JAUGE_MINCE` : une jauge est une barre mince. vc33 perdait les lignes 0-7 et 56-63, masquées comme interface.
  - `FREUD_ANALYSE` : un bloc « ANALYSIS BY THE CODE » à chaque étape, qui reprend la comptabilité des raisonneurs : cases qui ont changé (le reste statique), issues de chaque sorte d'action avec leur coût sur la jauge (les issues gratuites sont des sondes), compteurs (la ligne 53 de sb26, que notre détecteur ignorait), formes répétées avec couleurs et positions.
  - Test `analyse/test_analyse.py` : sur sb26, il retrouve ce que Sonnet avait trouvé (sélection gratuite à 20 cases, échange à 52 cases et +1 sur le compteur, panneau cible bleu-vert-jaune-violet).
- *12 suites de tests* : toutes passent, options coupées comme ouvertes. Code `freud-arc-code-h7` (4490f4a).
- *Vague de samedi*, 25 jeux, passerelle à 8 min, **2 h de jeu par bras** pour mesurer l'endurance (la durée par jeu de la compétition) :
  - **L58b** : réglages de v58b (le témoin) ;
  - **L67** : v58b + H6 + H7 (`FREUD_RELANCE=40`, `FREUD_JAUGE_MINCE=1`, `FREUD_ANALYSE=1`) ;
  - **banc C** : Qwen sur les **mêmes** paquets T1-T4 que les raisonneurs de pointe, avec réflexion. 3 tirages par paquet, en texte brut puis précédé d'une méthode écrite par nous (la synthèse des 6 points). Jugé en local par le même juge.
- *Décision pour L67 contre L58b*. L67 devient le candidat à la soumission si les trois critères tiennent :
  - (a) au moins 40 % de ses niveaux viennent de la 2e moitié de ses appels ;
  - (b) au moins 10 % de niveaux de plus que L58b ;
  - (c) le garde-fou est tenu : sortie médiane d'au plus 2 000 jetons par appel.

  S'il fait moins de niveaux que L58b, H6 et H7 sont réfutés ensemble, et on les sépare ensuite.
- *Décision pour le banc C* :
  - si Qwen atteint au moins 15/20 sur T3 ou T4 à information égale, **la représentation est le levier**. On va plus loin dans H7, jusqu'au journal en texte ;
  - sinon, **le modèle est le verrou**. Il faudra plus de réflexion aux moments clés, le conseil de vues (H5), ou un autre modèle.

**Banc C, résultat (17/10, 01 h 11 UTC) : le modèle est le verrou, en raisonnement long d'un seul tenant.** 42 réponses (T1-T7, brut et méthode, 3 tirages).
- **0 `predict` sur 42** : 41 réponses sont coupées à 32 768 jetons de réflexion, et la dernière s'arrête à 17 320 jetons sans code.
- Qwen ne tourne pas en rond : presque aucune ligne n'est répétée. Il dépouille les transitions à la main, comme Argon, mais ne converge jamais vers une règle écrite.
- La méthode écrite en tête n'y change rien.
- *Lecture*, selon la règle écrite avant : ce n'est pas la représentation qui manque, c'est la capacité à conclure seul un long raisonnement. C'est aussi le constat d'Argon (« au-delà de ~2 500 jetons d'un seul tenant, le modèle se dégrade »).
- *Conséquence* : le **code** fait l'analyse et la vérification, et le modèle ne fait que des choix courts et contraints (rôles, candidats). Le format de ce banc (texte seul, sans REPL) est plus dur pour Qwen que notre harnais ; il ne dit rien de Qwen avec ses outils.

**Épreuve d'adaptation T5-T7 (E55, réponses du 16/10 au soir, jugées le 17/10).** Sonnet 60/60 et Argon 59/60. T5 d'Argon a été jugé après correction d'une espace d'indentation, comme T4. Les deux retrouvent la règle d'un niveau neuf à partir des niveaux résolus, y compris la chaîne de 4 niveaux de tu93, où la règle évolue. Les planchers « rien ne change » sont 7, 10 et 11/20.

**Relecture n° 6 (Argon 16/10 22 h 42, Sonnet 22 h 47 ; `relectures/n6_*.txt`) : synthèse et décision.**
- *Les deux convergent* :
  - le flux de contrôle passe au code ;
  - un contexte de taille fixe, reconstruit à chaque appel à partir de registres tenus par le code et des 2-3 derniers échanges, remplace la conversation de 64 k et sa compaction ;
  - des sondes automatiques ;
  - des règles par gabarits ou deltas d'objets, départagées par le code, puis un planificateur automatique (A*/BFS) dès qu'une règle est exacte ;
  - un plafond de réflexion ;
  - l'hibernation ou l'abandon des niveaux enlisés ;
  - aucun masquage destructif ;
  - un banc métamorphique (couleurs permutées, rotations) et des jeux verrouillés ;
  - une répétition à 110 jeux.
- *Sonnet, en plus* : classement = local × T × G. L'essoufflement (T) n'explique qu'environ ×1,5 des ×5 d'écart avec la solution publique ; le reste (G) viendrait du sur-ajustement aux 25 jeux ou de la plomberie. Il propose un test de ramification depuis les états bloqués, et un proxy de G calibré sur l'ordre publique ≫ S1 > S2.
- *Mesures faites en réponse, sans GPU (E56)* :
  - « S2 remplit la fenêtre plus vite » est **réfuté** : 4,1 compactions pour 100 appels contre 3,8-3,9 ;
  - la composition du score locale est la même que celle de la solution publique (efficacité ~105/115, rang moyen ~2,3) : l'écart local tient au nombre de niveaux ;
  - les appels de plus de 2 000 jetons écrits font 20 % des appels et 62 % des jetons générés ;
  - côté plomberie, les plafonds sont hors de cause : 3 000 actions et 100 000 appels par jeu, jamais atteints.
- *Ce qu'on retient, dans l'ordre* :
  1. **Localiser G** : étalonnage de la solution publique à 2 h (ci-dessous).
  2. **H8, fenêtre glissante** : le contexte est reconstruit par le code à chaque appel, sans compaction. C'est le chantier sur lequel les deux relecteurs convergent.
  3. **Plafond de réflexion** : réglage existant (`FREUD_PLAFOND`), à mesurer à 2 h.
  4. **Banc métamorphique**, sous forme de passerelle perturbée, qui vaut pour n'importe quel agent.
  5. **Moteur de règles côté code**, mesuré d'abord hors ligne sur T1-T7.

**Étalonnage de la solution publique à 2 h, protocole écrit AVANT le calcul (17/10, 03 h 40).**
- *La question* : notre banc de 2 h reproduit-il l'écart du classement ? Au classement, la solution publique fait ~29,5 et S1 7,88, soit un rapport de ~3,7. Sur le banc de 50 min, 15,88 contre ~11,7, soit ~1,36.
- *L'essai* : leur notebook tel quel. Seule leur cellule de réglages change : 1 passage, 25 jeux de front, 7 254 s par jeu, ce qui est leur propre formule locale (532 min × 25 / 110). Il est comparé à l58a (S1, 2 h), qui tourne en même temps.
- *Décision* (rapport des scores publique / l58a) :
  - **≥ 2,5** : le banc de 2 h reproduit l'essentiel de l'écart. L'endurance est le levier, et le banc de 2 h devient l'instrument de sélection ;
  - **≤ 1,6** : l'écart n'apparaît pas en local, même à 2 h. G (jeux cachés ou plomberie de la compétition) domine : priorité au banc métamorphique et à la répétition à 110 jeux avec le vrai modèle ;
  - entre les deux : les deux pistes, à parts égales.
  - Le rapport des niveaux est donné à côté.

**Vague de samedi, résultat (17/10, 03 h 32 UTC) : S3 NON envoyée, selon la règle ; H6 + H7 non établi.**

| bras (2 h) | niveaux | score | appels | 2e moitié | sortie médiane | niveaux / 100 appels selon l'ancienneté : 0-39, 40-79, 80-119, 120+ |
|---|---|---|---|---|---|---|
| l58a (S1) | 65 | 21,46 | 4 336 | 29 % | 798 | 1,93, 1,05, 0,87, 0 |
| l67a (S1 + H6 + H7) | 67 | 23,57 | 3 821 | 23 % | 967 | 2,44, 0,68, 0,51, 0,34 |

- *Décision automatique* (`decide_s3.py`) : le critère (a) n'est pas tenu (23 %, il fallait 40 %), ni le critère (b) (67 niveaux contre 65, il en fallait 71,5). Rien n'est envoyé.
- *Écart apparié* : +2 niveaux, intervalle à 90 % de −7 à +11 ; mieux sur 7 jeux, moins bien sur 6. **Pas d'effet établi.**
- *Lecture, à confirmer* :
  - avant 40 appels sur un niveau, l67a rend plus (2,44 contre 1,93) : l'analyse du code (H7) aiderait à comprendre vite ;
  - après la relance (H6, à 40 appels puis tous les 30), il rend moins (0,68 contre 1,05, puis 0,51 contre 0,87) : la relance semble nuire ;
  - il réfléchit plus (967 jetons écrits par appel contre 798), donc fait 12 % d'appels de moins.
  - Prochain essai naturel : **H7 seul**, sans H6.
- *Endurance* : sur 2 h, S1 passe de ~48 à 65 niveaux (×1,35 pour 2,4 fois plus de temps). La part en 2e moitié tombe à 29 %.
- *Facteur classement/local de S1 à 2 h* : 7,88 / 21,46 = **0,37** (0,67 à 50 min). L'étalonnage de la solution publique à 2 h dira si elle garde son avance.

**Étalonnage de la solution publique à 2 h, résultat (17/10, 05 h 19 UTC) : l'endurance est le levier principal, et le banc de 2 h la voit.**

| | 50 min | 2 h | rapport 2 h / 50 min |
|---|---|---|---|
| solution publique : niveaux | 54 | **109** (8 jeux gagnés) | ×2,0 |
| solution publique : score officiel recalculé | 17,6 | **51,7** (son propre score moyen : 48,1) | ×2,9 |
| notre S1 (v58a, puis l58a) : niveaux | 48 | 65 | ×1,35 |
| notre S1 : score | 13,15 | 21,46 | ×1,6 |

- *Rapport publique / S1 à 2 h* : **~2,2 à 2,4** en score, 1,68 en niveaux. Au classement, il vaut ~3,7 ; à 50 min, 1,36. Selon la règle écrite avant (≥ 2,5 / ≤ 1,6), c'est **la zone du milieu**. Mais le banc de 2 h reproduit déjà l'essentiel de l'écart : 60 % sur une échelle logarithmique.
- *Ce que ça veut dire* :
  - La solution publique convertit le temps en niveaux, et nous presque pas. Elle continue de franchir des niveaux jusqu'au bout ; nous plafonnons.
  - **L'endurance est notre premier levier**, et le banc de 2 h est l'instrument qui la mesure. Celui de 50 min nous trompait, ce qui explique S2.
  - Le reste de l'écart (×3,7 contre ×2,2-2,4) peut venir des jeux cachés (G) ou de la durée plus longue en compétition. La moitié des moyens va au proxy métamorphique, selon la règle.
- *Conséquences immédiates* :
  - **H8 (l68, en cours) devient l'essai central.** C'est le changement d'architecture le plus proche de la leur : un contexte neuf et riche à chaque tour.
  - Le score à 2 h devient le critère des bras, avec la mesure de l'écart apparié.

**Autopsie différentielle (18/10, nuit ; dossier n° 7 préparé pour Argon et Sonnet, et mon propre dépouillement).**
- *Méthode* : pour cinq niveaux où nous échouons et où l'agent public réussit (cn04 n1, ls20 n1, tr87 n1, sp80 n2, tu93 n5), on lit les deux traces, appel par appel (`analyse/dossier_autopsie.py`, `relectures/n7/`).
- *Deux profils d'échec, aucun ne vient du modèle seul* :
  - **la paralysie**. Sur cn04, 98 appels pour 24 actions en tout ; 72 appels de suite sans action ; le modèle touchait au but à l'appel 16, puis s'est perdu dans l'analyse de son historique. Sur tu93 n5, 89 % d'appels sans action.
  - **l'agitation**. Sur ls20, 104 actions contre 40 pour l'agent public ; sur sp80 n2, 240 contre 28.
- *Trois défauts de NOTRE harnais, constatés dans les traces* :
  1. La ligne de statut disait « budget 3000 » (notre plafond technique). Le modèle en concluait « Budget is 3000 total across 6 levels; plenty », alors que la barre du jeu ne permettait que 32 actions sur cn04, et ~30 par essai sur sp80. L'agent public avait compté la barre dès son 4e tour (« real constraint, be efficient »).
  2. Notre rapport de différences ne reconnaissait pas les rotations : SPACE sur cn04 donnait « reshaped » et des déplacements incohérents (−6,−3) et (−12,−9). L'agent public lisait « rotated_by 90 ».
  3. Rien n'empêchait 72 appels d'inspection de suite. L'agent public finit chaque tour par des actions.
- *Correctifs v4.34 (code `freud-arc-code-h9`, 581cc0b ; test 15/15, 12 suites passées)* :
  - `FREUD_ROTATIONS` : une rotation d'objet composite est dite en une phrase (« ROTATED 90 degrees CLOCKWISE … ») ;
  - `FREUD_BUDGET_JEU` : le code apprend la barre (modèle floor(q·t + φ) de l'apprenant, remis à zéro au game over) et dit combien d'actions il reste. Le statut ne dit plus « budget 3000 ». Exemple sur sp80 : « 13 left, so about 6 more actions » ;
  - `FREUD_AGIR=K` : un second outil, `play`, joue directement des actions. Après K appels de suite sans action, un appel `python` qui ne joue rien est **refusé sans être exécuté**. La contrainte est mécanique, pas une consigne, et les deux outils restent toujours offerts pour ne pas casser le cache.

**l72 = S4b + v4.34, protocole (18/10). Note de traçabilité** : écrit à 00 h 05 UTC, quelques minutes APRÈS le lancement de l72 (23 h 58 UTC), une première écriture ayant échoué. Aucun résultat n'existait alors : l72 venait de démarrer.
- *Le bras* : la configuration exacte de l71 (10 requêtes, 60 Mamba, 10 places, fenêtre 128 k), plus `FREUD_ROTATIONS=1`, `FREUD_BUDGET_JEU=1`, `FREUD_AGIR=3`, code h9, 2 h. Comparé à l71.
- *Processus attendus* :
  - (a) la part d'appels sans action baisse nettement (S1 : 63 %) ;
  - (b) le nombre d'actions par niveau franchi baisse ;
  - (c) il y a peu de refus inutiles : le nombre de refus est rapporté.
- *Décision* :
  - **candidat au classement** si les niveaux sont au moins ceux de l71 (69) ET que (a) et (b) bougent dans le bon sens. Un essai ne peut pas établir un gain de moins de 30 % (E59) : c'est le classement qui tranchera ;
  - **rejeté** sous 85 % des niveaux de l71 (59) ;
  - entre les deux : on décompose (chaque option seule).

**l72 et l73, résultats (18/10, 02 h 20 UTC) : progression nette ; l73 a le meilleur score mesuré.**

| 2 h, 25 jeux | l58a (S1) | l71 (S4b) | l72 (S4b + v4.34) | l73 (l72 + lettres) |
|---|---|---|---|---|
| niveaux | 65 | 69 | 75 | **80** |
| score | 21,46 | 26,93 | 28,04 | **33,91** |
| appels | 4 336 | 3 107 | 2 769 | 3 005 |
| **actions par niveau franchi** | 85 | 76 | 62 | **60** |
| **plus longue série d'appels sans action** | 74 | 30 | 12 | **7** |
| part d'appels sans action | 63 % | 52 % | 54 % | 54 % |
| refus (anti-paralysie) | — | — | 194 | 224 |
| rendement de 40 à 79 appels sur un niveau | 1,05 | 0,72 | 1,50 | **2,86** |

- *Écarts appariés* : l72 − l71, +6 niveaux (intervalle −12 à +24) ; l73 − l71, **+11** (−9 à +29). Ils restent dans le bruit d'un essai unique, mais tous les indicateurs vont dans le même sens.
- *Selon les règles écrites* :
  - l72 : niveaux au moins égaux à ceux de l71 (oui) ; (a) la part sans action ne baisse pas, (b) les actions par niveau baissent nettement. Ce n'est **pas un candidat net** au sens strict. Sonnet l'avait noté : c'est la longueur des séries sans action qui distingue les deux agents, pas leur part, et elle tombe de 30 à 12.
  - l73 : il dépasse l72 (80 contre 75). La vue en lettres est retenue **sous réserve du proxy métamorphique**, pas encore passé.

**l74 = le nouveau tour complet (v4.35), protocole écrit AVANT l'essai (18/10, 02 h 35 UTC).**
- *Le bras* : l73, avec en plus `FREUD_TIMELINE`, `FREUD_SEG2`, `FREUD_TOLERANT`, `FREUD_TOUR_FERME`, `FREUD_IMAGE_DIFF`, `FREUD_FONCTIONS` et `FREUD_EFFACE`, et `FREUD_MONDE=0` (ni ligne AVATAR, ni `goto`, ni REMOTE EFFECT). Code h11, 2 h. Répétition complète passée avec ces 51 réglages exacts.
- *Décision* :
  - **candidat** s'il fait au moins autant de niveaux que l73 (80) ;
  - **rejeté** sous 85 % de l73 (68) ; on garde alors l73 ;
  - entre les deux : on décompose.

**Contrainte du classement découverte le 18/10 : une seule soumission en attente à la fois.** Une soumission rejoue 9 h sur les jeux cachés : on ne peut donc en envoyer une nouvelle qu'une fois la précédente notée. La cadence réelle est d'environ deux soumissions par jour, et non une à volonté. Chaque envoi doit être le meilleur candidat du moment.

**l74, résultat (18/10, 06 h 48 UTC) : 81 niveaux, le meilleur rendement par appel mesuré ; candidat selon la règle → S4d.**

| 2 h, 25 jeux | l71 (S4b) | l73 | **l74 (nouveau tour)** | solution publique |
|---|---|---|---|---|
| niveaux | 69 | 80 | **81** | 109 |
| score | 26,93 | 33,91 | 32,07 | ~52 |
| appels | 3 107 | 3 005 | **2 346** | 2 311 |
| niveaux pour 100 appels | 2,22 | 2,66 | **3,45** | 4,7 |
| actions par niveau franchi | 76 | 60 | **51** | 50 |
| part en 2e moitié | 29 % | 27 % | **33 %** | 48 % |
| sortie médiane par appel | 750 | 854 | 1 178 | ~1 850 en moyenne |

- *Écarts appariés* :
  - l74 − l73 : +1 (intervalle −14 à +18) ;
  - **l74 − l71 : +12 (intervalle 0 à +24), mieux sur 12 jeux et moins bien sur 4.** C'est la première fois qu'un intervalle exclut presque zéro.
- *Santé* : 155 refus et 45 `NameError` (la purge des variables oblige à recalculer), aucune trace d'erreur dans le cadre. Jeu par jeu, les écarts de variance habituels restent (cd82 0 → 6, sb26 1 → 4 ; tr87 5 → 1).
- *Décision* : selon la règle approuvée (au moins 80 niveaux), **S4d** est envoyée le 18/10.
- *Lecture* : nos actions par niveau rejoignent celles de l'agent public (51 contre 50), et notre rendement par appel s'en approche (3,45 contre 4,7). L'écart restant tient au nombre d'appels utiles (2 346 contre 2 311, pour 81 niveaux contre 109) et à l'endurance (33 % contre 48 %).

**S4b au classement : 7,75 (n° 57329263, notée avant 08 h 28 UTC le 18/10), contre 7,88 pour S1.**
- *Selon la règle écrite avant le score* (7,9 ou moins : le gain ne se transpose pas), **le gain local de l71 ne se retrouve pas au classement.** La prévision (8 à 12, centre ~9,5) était trop haute.
- *L'erreur vient de la prévision, pas du banc* : le gain de l71 n'avait jamais été établi. En niveaux : +4, intervalle à 90 % de −14 à +21. En score apparié par jeu (`analyse/score_par_jeu.py`, 18/10) : **+25 %, intervalle à 90 % de −19 % à +67 %**. La prévision a pris le point pour un acquis. **Une prévision part désormais de la borne basse de l'intervalle.**
- *Pourquoi le score est si bruité* :
  - le score d'un jeu pondère chaque niveau par son rang (ar25, 6 niveaux sur 8 : 21/36 = 58,3) ; les derniers niveaux pèsent le plus ;
  - un jeu bascule entre ~5 et ~100 d'un essai à l'autre : sb26 95,7 (l58a) → 2,8 (l71) ; tr87 0 (l71) → 100 (l72) ; cd82 87,5 (l71) → 0 (l73) → 90,1 (l74) ;
  - entre l73 et l74, d'espérance voisine, l'écart-type d'une différence est de **18 %** sur 25 jeux.
- *Le classement est bruité lui aussi (inférence, non mesurée)* :
  - le classement public ne porte que sur ~55 jeux cachés (relecture n° 6), où nous marquons trois à quatre fois moins (plus de jeux à zéro) ;
  - en transposant la dispersion par jeu de notre banc, l'écart entre deux soumissions aurait un écart-type de **12 à 26 %** ;
  - S4b − S1 (−1,6 %) est donc compatible avec un vrai effet de −25 % à +25 % au moins. Le classement ne confirme pas S4b, sans prouver que la mémoire est sans effet ;
  - un écart de moins de ~25 % entre deux soumissions ne se lit pas.
- *Une hypothèse jamais testée* : la configuration de S4b (10 places, 60 états Mamba, fenêtre 128 k) n'a jamais joué 110 jeux avec le vrai modèle. Le calcul qui écartait l'hypothèse « échelle » (15/10) portait sur S1 : 20 places et des contextes de 24 k.
- *Quota* : une soumission par jour (« 0 submissions remaining today » après l'envoi de S4d). La note du 18/10 sur « deux par jour » est fausse. Le prochain envoi est possible le 19/10 après 00 h UTC, et seulement une fois S4d notée.

**S4d, ce qui la distingue de S4b, et prévision révisée.**
- C'est le premier bras dont l'avance sur S1 est établie sur le banc :
  - l74 − l58a : +16 niveaux (intervalle à 90 % de +3 à +28 ; mieux sur 14 jeux, moins bien sur 3) ;
  - en score : **+49 % (de +7 % à +91 % ; mieux sur 18 jeux, moins bien sur 3)**.
- *Prévision révisée, écrite APRÈS le score de S4b et AVANT celui de S4d (18/10, ~10 h 15 UTC).* La prévision d'origine (02 h 45 UTC : 9 à 16, centre ~12) reste au journal.
  - **Centre ~9, plage 7 à 12.** Deux modèles à parts égales :
    - le gain du banc se transpose au prorata : facteur commun de S1 et S4b, (7,88 + 7,75) / (21,46 + 26,93) = 0,32, d'où ~10,4 ;
    - il ne se transpose pas : ~7,8.
  - Le bruit du classement s'ajoute.
- *Lecture* :
  - **10,5 ou plus** : le nouveau tour se transpose, et l'autopsie différentielle reste la méthode ;
  - **8,5 ou moins** : même un gain établi sur le banc ne passe pas ; le lien banc → classement est à reconstruire (jeux cachés, ou échelle à 110 jeux), et le proxy métamorphique et la répétition à 110 jeux passent devant ;
  - entre les deux, rien de conclu ; le banc différentiel des niveaux bloquants (dossier n° 8, question 4) départagera.

**S4d au classement : 14,47 (n° 57346671, notée vers 16 h UTC le 18/10), contre 7,88 pour S1 : +84 %.**
- *Contre les prévisions écrites avant* : centre ~12 (plage 9-16) avant le score de S4b, puis centre ~9 (plage 7-12) après. 14,47 dépasse le seuil de 10,5 : **le nouveau tour passe aux jeux cachés**, et plus qu'au prorata. Le facteur classement/banc vaut 0,45 pour S4d, contre 0,37 pour S1 et 0,29 pour S4b. Ma révision après S4b était trop prudente.
- *Ce que ça valide* : la méthode qui a produit v4.34-v4.35, l'**autopsie différentielle** (nos traces contre celles de l'agent public, défauts de NOTRE harnais corrigés derrière des options). Elle a donné le premier gain établi sur le banc (+49 %, intervalle de +7 à +91 %), et il se transpose.
- *Ce que ça ne dit pas* : quel correctif a compté (le bundle est passé en bloc), ni le bruit du classement. Tufa l'estime grand : leur même envoi a fait de 0,77 à 1,30 (jalon 1).
- *Décision de l'utilisateur (18/10, ~16 h 45 UTC)* : **aucun nouvel envoi avant d'avoir exploré d'autres leviers.** Les tests en cours (banc D) doivent aider à choisir lesquels. La proposition d'envoi du 19/10 (S5 = l75) est donc suspendue.

**S6, envoyée le 19/10 à 21 h 57 UTC à la demande de l'utilisateur** (1er envoi en erreur vers 23 h 00 UTC : « A system error », une panne côté Kaggle et non une exception de notre notebook ; renvoyée à 23 h 22 UTC, même version 9) (« soumettre avec les corrections faites jusque-là pour voir comment on avance ; on a à peine 2 semaines »). La règle « aucun envoi avant d'avoir exploré les leviers » est levée par lui.
- *La configuration* : notebook version 9, code h16 (42c3cfc). C'est S4d plus 20 réglages, et rien d'autre :
  - v4.36 et l'anti-paralysie à 5 hors erreurs, avec le plafond de réflexion à 6 000 (l75) ;
  - les leviers du dossier n° 9 (l76) : élagage, coupe-boucle en flux, outils9, variables par niveau, horloge, nouveautés, plafond mémoire des REPL ;
  - v4.40 (dossier n° 10) : rapports refaits, `letters()`, exécuter puis prévenir, sans `play`, bandeau, consigne des appels.
  Les deux réglages de journalisation propres au banc sont retirés. Répétition locale passée avec ces réglages exacts.
- *Ce qui n'est PAS mesuré* : aucun de ces paquets n'a encore tourné sur le banc de 2 h (l75s, l76 et l77 partent le 24/10). Seule la plomberie des leviers n° 9 a été validée sur GPU (f1).
- **Prévision, écrite AVANT le score (19/10, 22 h 05 UTC)** : **centre ~16, plage probable (80 %) de 11 à 22.**
  - La valeur vraie de S4d est ~13 (Sonnet : 12,7 ± 2,1 ; 14,47 était le meilleur de quatre envois).
  - Le gain attendu du paquet est ×1,2, avec une chance sur cinq de régression : la combinaison n'a jamais tourné.
  - Le bruit d'un envoi unique est de ±25-30 %.
- *Lecture* :
  - **20 ou plus** : le paquet porte nettement ; S6 devient la base, et le candidat « sûr » des deux finalistes ;
  - **entre 12 et 20** : un seul envoi ne tranche pas ; les bras du 24/10 (l76 et l77 contre l75s) décomposent ;
  - **11 ou moins** : régression probable ; on décompose (S5 = l75 seul, ou S4d renvoyée) avant tout nouvel ajout.
- *Le classement au moment de l'envoi* (4 520 équipes) :

| rang | 1 | 3 | 10 | 20 | 50 | 100 | 200 | 500 | 1 000 | 1 500 | 2 000 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| score | 68,9 | 52,8 | 43,9 | 37,3 | 34,4 | 33,4 | 32,3 | 30,6 | 28,5 | 25,2 | 2,6 |

  14,47 y vaut la 1 714e place. Le gros du peloton (rangs 200 à 1 500, entre 25 et 32) n'a presque pas bougé depuis le 18/10. Le haut, lui, a monté : 44 au 10e rang, contre 41,7.

**Le classement complet (18/10, 20 h UTC ; 4 476 équipes, date limite le 2/11 à 23 h 59).**
- Nous sommes **1 673e** avec 14,47.
- Les seuils sont très tassés :

| rang | 1 | 2 | 3 | 10 | 20 | 50 | 100 | 200 | 500 | 1 000 | 1 500 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| score | 68,9 | 67,5 | 50,4 | 41,7 | 37,3 | 34,4 | 33,2 | **32,1** | 30,4 | 28,3 | 24,8 |

- ~1 500 équipes se serrent entre 25 et 34 : sans doute l'agent public (même modèle que nous, ~28-31,5), plus ou moins retouché.
- **Le top 200 demande ~32, soit ×2,2** ; le top 50, ~34,4 ; le top 10, ~42. Il faut battre l'agent public, avec notre propre ingénierie (consigne de l'utilisateur : ne pas recopier).

**Essais du 24/10, protocole écrit AVANT (19/10, 00 h 45 UTC). Ils partent automatiquement au retour du quota (tâche « FREUD-ARC lancement 24-10 »).**
- **l75s** (2 h, 25 jeux) : l75 = S4d + v4.36 + plafond de réflexion 6 000 + anti-paralysie à 5 hors erreurs, avec le journal complet (conversation au début de chaque niveau, code entier). Il est à la fois la mesure de l75 sur le banc de 2 h et la source du banc D v2.
- **l76** (2 h, en parallèle) : l75s + tous les leviers du dossier n° 9 que f1 a validés : `FREUD_ELAGUE=6`, `FREUD_FLUX=1`, `FREUD_OUTILS9=1`, `FREUD_EFFACE=2`, `FREUD_HORLOGE=1`, `FREUD_NOUVEAU=1`, `FREUD_REPL_MEMOIRE_GO=8`.
  - C'est la mesure directe de ces leviers ensemble, y compris ceux qui agissent sur le temps (coupe-boucle, élagage) et que le banc D, plafonné en appels, ne voit pas.
- **Décisions** :
  - l76 contre l75s, appariés par jeu (intervalle à 90 %, score et niveaux) ;
  - **l76 devient la base** si ses niveaux sont au moins ceux de l75s ET si ses processus vont dans le sens prévu : moins de compactions, plus de niveaux pour 100 appels, part de la 2e moitié en hausse ;
  - **sinon on décompose** au banc D v2 (bras l75 + un levier à la fois), depuis les instantanés de l75s.
- *Rappel* : un essai de 2 h ne voit que des écarts d'environ 30 %. Le banc D v2 tranche ensuite levier par levier.

**Relecture n° 10 et v4.40 (19/10, soir) : les rapports d'action refaits.**
- *Le constat, mesuré avant de coder* (`analyse/frequences_n10.py`, 2 346 appels de S4d) :
  - la barre du bord décrite comme un objet : 15,5 % des appels, 25 jeux ;
  - les lignes de séquence coupées à 170 caractères : 12,2 %, 21 jeux ;
  - « N identical … which went where is ambiguous » : 8,6 %, 18 jeux ;
  - l'animation comparée à l'image finale, donc décrite à rebours : 7,2 %, 17 jeux ;
  - REFUSED : 6,6 % ;
  - G() imprimé en chiffres collés : 2,6 %, 17 jeux ;
  - un appel `play` est suivi d'un appel sans action 50 fois sur 100, contre 34 pour un appel python qui joue.
- *La vérification contradictoire* (quatre cas sur cinq, détail au journal) confirme les effets de quatre défauts du rapport sur le modèle :
  - le faux déplacement du rail de sk48, par occlusion ;
  - le bras de sk48 décrit en micro-objets ;
  - l'« eau qui monte » de bp35, lue sur une frame d'animation ;
  - le clic de dc22 qui ne touche que la barre.
  Elle confirme aussi la confusion au changement de niveau (dc22) et l'alternance `play` / relevé (wa30).
- *v4.40, chaque correctif derrière une option, désactivée par défaut* :
  - **`FREUD_RAPPORT2=1`**, dans `travailleur.py`. Les barres d'un bord (minuteur, compteur) sont reconnues dès la PREMIÈRE action et résumées en fin de ligne (« bar at row 63: white 59 -> 58 cells, purple 5 -> 6 cells ») ; une action qui ne bouge qu'une barre est « only the INTERFACE changed ». Les pièces collées qui bougent ensemble font une seule phrase, comme la tête de sk48 et son bras (« object (60 cells, 17 pieces) »). Ce qu'un corps en mouvement couvre ou découvre est dit « covered / uncovered », et le sol sous lui n'est plus décrit. Les jumeaux sans appariement sûr sont appariés au plus proche, avec la mention « assumed », ou seulement comptés. On distingue « merged » et « split ». Les cases qu'aucune phrase n'explique sont données par couleurs (la poche noire de bp35). L'animation est comparée au plateau d'AVANT l'action. Les lignes de séquence sont coupées entre deux phrases, les déplacements d'abord. Le clic dit ce qu'il touche, la mort dit ce que le coup fatal a fait et où le relire dans H, la ligne de budget ne paraît que pour une vraie barre, et `plan()` explique un échec.
  - **`FREUD_ASCII=1`** : `letters()`, une lettre par case, et une note quand le code colle des chiffres de G().
  - **`FREUD_AGIR_AVERTIR=1`** : l'appel qui atteint le seuil anti-paralysie est EXÉCUTÉ et prévient que le suivant devra jouer. Le seuil ne bouge pas.
  - **`FREUD_JOUER=0`** : plus d'outil `play` ; on joue en python et on peut regarder dans le même appel.
  - **`FREUD_BANNIERE=1`** : un bandeau ouvre le premier message d'un niveau neuf.
  - **`FREUD_CONSIGNE_APPELS=1`** : « Thinking and Python are free » devient « Thinking costs no score, but every call costs time ».
- *Vérifications locales* :
  - `analyse/test_v440.py` : 13 situations réelles rejouées depuis les journaux de l74, plus des cas fabriqués ; chaque option est testée avec et sans ; aucun échec.
  - Les 19 suites de tests existantes passent sans changement, options éteintes.
  - La répétition locale de soumission passe avec les réglages exacts de l77 ; les nouvelles phrases figurent dans ses journaux.
- *Rejeu des 1 180 appels qui jouent de S4d* (`analyse/rejoue_rapports.py`, 25 jeux, réglages de l76, aucune divergence de niveaux), sans puis avec `FREUD_RAPPORT2` :

| défaut | sans | avec |
|---|---|---|
| animation décrite à rebours | 144 appels (17 jeux) | 0 |
| « identical … ambiguous » | 185 (17 jeux) | 0 |
| ligne coupée au milieu d'une phrase | 359 (24 jeux) | 1 (une mort dans une séquence ; gardée entière depuis) |
| barre décrite comme un objet | 347 (25 jeux) | 24 (4 jeux : faux positifs du détecteur, effets d'animation réels) |
| caractères de sortie par appel | 916 | 923 |

- *Le rejeu a servi à corriger le correctif.* Cinq erreurs de conception y sont apparues :
  - la salle de sk48, une grande région qui n'est pas le fond, était prise pour un couvreur ;
  - la tête de sk48 passait après vingt petites pièces et tombait dans la coupe ;
  - le sol sous l'avatar de ka59 était « split / merged » à chaque pas ;
  - une barre était comptée deux fois (horizontale et verticale) ;
  - la ligne de mort était coupée dans une séquence.
  Chacune est corrigée et testée.

**Bras l77 du 24/10, protocole écrit AVANT (19/10, 23 h UTC).**
- **l77** = l75s + `FREUD_RAPPORT2`, `FREUD_ASCII`, `FREUD_AGIR_AVERTIR`, `FREUD_BANNIERE`, `FREUD_JOUER=0`, `FREUD_CONSIGNE_APPELS` (code h16). 2 h, 25 jeux.
- Il est comparé à **l75s**, et non à l76 : les deux paquets (dossier n° 9 et dossier n° 10) sont mesurés chacun contre la même référence, le même jour.
- *Lancement* : deuxième vague, dès qu'une place se libère. Au plus deux notebooks GPU à la fois ; la tâche planifiée passe toutes les 30 min le 24/10 (`kaggle/lance_24.py`). La reprise de D1 part en dernier.
- **Décisions, appariées par jeu comme pour l76** :
  - **l77 est candidat** si ses niveaux sont au moins ceux de l75s ET si ses processus vont dans le sens prévu :
    - aucune ligne coupée au milieu d'une phrase ;
    - moins d'appels sans action ;
    - moins de refus ;
    - plus de niveaux pour 100 appels.
  - Il est **rejeté** sous 85 % des niveaux de l75s.
  - Entre les deux, on décompose au banc D v2.
  - **Si l76 et l77 sont tous deux candidats**, le bras suivant les réunit (l78). Les deux paquets touchent des choses différentes : la mémoire et la boucle pour l'un, le rapport et l'interface pour l'autre.

**Bras l78 et l78m du 24/10, protocole écrit AVANT (20/10, 00 h 30 UTC), après l'envoi de S6.**
- **l78** = la configuration exacte de S6 (l76 + v4.40, code h16) sur le banc de 2 h, journal complet compris.
  - Il donne le facteur classement/banc de S6. Jusqu'ici : S1 0,37 ; S4b 0,29 ; S4d 0,45 ; l'agent public ~0,6.
  - Il dit aussi si le tout fait mieux que ses parties (l75s, l76, l77, le même jour).
- **l78m** = la même configuration sur les copies perturbées des 25 jeux (couleurs permutées, quarts de tour, miroir), 2 h.
  - Le proxy métamorphique avait prédit la chute de S2 au classement : sur jeux perturbés, S2 faisait 0,65 de son score, S1 0,98, l'agent public 1,10 (50 min).
  - **Aucune configuration depuis S2 n'y est passée**, alors que S4d et S6 ajoutent des aides de perception : vue en lettres, rapports par objets, conventions.
- **Décisions** :
  - si l78m / l78 ≥ 0,95 (niveaux et score), les aides se transposent ;
  - si ≤ 0,80, elles sont sur-ajustées aux 25 jeux. On décompose alors par bras perturbés, une aide retirée à la fois, en commençant par la vue en lettres, `FREUD_RAPPORT2` et les conventions de la consigne ;
  - entre les deux, on note et on surveille.
- *Lancement* : `kaggle/lance_24.py`, deux bras GPU à la fois :
  - vague 1 : l75s, l76 ;
  - vague 2 : l77, l78 ;
  - vague 3 : l78m, l79 ;
  - vague 4 : la reprise de D1.
  Environ 15 h des 30 h de la semaine.

**v4.41 et bras l79, protocole écrit AVANT (20/10, 01 h UTC).**
- *Le constat* : la carte des écarts avec l'agent public sur notre banc (même modèle, 2 h, 25 jeux).
  - 7 jeux font 27 des 28 niveaux d'écart : tr87, r11l, tu93, sb26, s5i5, ls20, cn04.
  - Une fois un jeu compris, il franchit les niveaux suivants en 2 à 9 appels (sb26 : 2 chacun du niveau 3 au niveau 7) ; nous en dépensons 16 à 50.
  - Il joue 3,9 actions par appel sur sb26, et souvent une séquence entière calculée par son code (13 clics d'un coup) ; nous jouons 1,3 action par appel en moyenne.
  - Sa consigne d'action (« laisse ton code choisir, et joue la séquence en un appel ») revient À CHAQUE TOUR, à la fin du message. La nôtre n'est dite qu'une fois, au début de la conversation. Nos essais de consigne qui n'ont rien changé étaient tous de ce type.
- *v4.41* (h17, e2e84e7) :
  - **`FREUD_PIED=1`** : une consigne d'action courte, en dernier dans chaque message d'étape, après les images ;
  - **`FREUD_AUDIT_APPELS=N`** : le seuil de l'audit des croyances, réglable (24 par défaut).
  Tests : `analyse/test_v441.py`, aucun échec ; les suites liées sont inchangées ; la répétition de S7a passe, et la consigne arrive bien au modèle.
- *Écarté sur mesure* : les objets autonomes (Sonnet D8). Seulement 5 actions sur 4 046 de S4d, toutes dans wa30 : un cas isolé (`analyse/mesure_autonomes.py`).
- **l79** = l78 + `FREUD_PIED` (code h17), le 24/10 en vague 3. Il est comparé à **l78**.
  - D'abord sur les processus, bien moins bruités que les niveaux : part d'appels sans action, actions par appel qui joue, appels par niveau franchi.
  - Puis sur les niveaux.
  - **Candidat** si la part d'appels sans action baisse d'au moins 5 points ET si les niveaux sont au moins ceux de l78.
  - **Rejeté** si ses niveaux tombent sous 90 % de l78.

**Règle du choix de S7, écrite AVANT le score de S6 (20/10, 01 h UTC).**
- **S6 à 12 ou plus** : S7 = **S7a** (S6 + `FREUD_PIED`, prête : version à pousser, répétition passée), envoyée le 20/10.
- **S6 sous 12** : S7 = **S5** (l75 : S4d + v4.36, plafond 6 000 et anti-paralysie à 5 hors erreurs ; prête depuis le 18/10). On cherche d'où vient la régression avant d'ajouter quoi que ce soit.

**S6 en erreur deux fois (19/10, « A system error. Please try resubmitting… ») : diagnostic sur CPU, nuit du 20/10.**
- *Ce qui distingue S6 de S4d* : le notebook est identique, au caractère près. Seuls changent le code (h11 → h16) et une vingtaine de réglages.
- *Écarté par mesure* :
  - le quota GPU (une version poussée à 01 h 03 UTC a démarré sur GPU et fini ; des relances décomptées auraient épuisé le quota depuis longtemps) ;
  - la mémoire des REPL (`analyse/memoire_repl.py` : code de f1 et de l74 rejoué dans de vrais REPL, 160 à 199 Mo chacun, identique avec `EFFACE=2` et `EFFACE=1`, soit ~18 Go pour 110 jeux sur 185) ;
  - le plafond mémoire posé par `preexec_fn` (40 REPL lancés ensemble depuis 40 fils, sous Linux, et numpy à 48 fils BLAS sous 8 Go : tout répond) ;
  - les rapports v4.40 sur des plateaux pathologiques (bruit, damier, mille points : au plus 6 s et 5 Mo) ;
  - le changement de `my_agent.py` (mêmes valeurs par défaut).
- *Suspect restant* : la coupe de flux du coupe-boucle (`FREUD_FLUX`). Le client ferme la connexion en pleine génération, et le serveur abandonne la requête (MTP, modèle hybride Mamba). Ce chemin n'a jamais été exercé sur Kaggle (f1 : 0 coupe sur 687 appels). Une panne du serveur GPU à cet endroit collerait avec une « system error » au bout d'une heure de jeu. L'autre hypothèse : une panne côté Kaggle (un fil du forum rapporte le même message, même avec un agent aléatoire).
- *Prête, non envoyée* : **S6b** = S6 + `FREUD_FLUX=0` (une seule variable ; notebook version 10). Envoi seulement sur décision de l'utilisateur.

**v4.42 et bras l80, protocole écrit AVANT (20/10, 05 h UTC).**
- *v4.42* (cda8acc) : `FREUD_DEBRIEF` et `FREUD_PORTAGE`, avec `rerun()` (E82).
- *Cible réaliste* (traces de l'agent public) :
  - lui franchit 1 niveau sur 79 en 1 appel, mais 53 % de ses niveaux, à partir du 2e, en 2 à 9 appels ;
  - nous, 21 % seulement.
  Le débrief vise à faire passer nos niveaux de la tranche « 10 appels et plus » (79 %) vers 3 à 9, pas à supprimer les appels.
- **l80** = l79 + `FREUD_DEBRIEF=1` + `FREUD_PORTAGE=1` (code h18), comparé à **l79**.
  - *Validité* : si moins de 30 % des niveaux franchis sont suivis d'un `solve_level` défini dans les 2 appels, le forçage est inopérant, et on ne conclut rien sur le mécanisme.
  - *Processus* : part des essais à blanc sans avertissement ; `rerun()` gagnants sur `rerun()` joués ; médiane des appels par niveau franchi, à partir du 2e.
  - **Candidat** si cette médiane baisse d'au moins 20 % ET si les niveaux sont au moins ceux de l79. **Rejeté** sous 90 % des niveaux de l79.

**Leviers d'Argon et de GPT vérifiés ligne par ligne (20/10, `relectures/n11/reponses/conseils/VERDICTS.md`, E83).**
- *Organisation* :
  - l'ordonnanceur de GPT, en version « voi40 », gagne +0,9 point de banc sur les mêmes données, mais rien hors échantillon (−0,35 et +0,03, table estimée sur 3 bancs, simulée sur le 4e) : infirmé ;
  - +16 % d'appels (14 requêtes) donnent +1 à +3 points ;
  - mettre en sommeil, échanger VRAM-RAM ou faire des branches parallèles ne rapporte rien (le décodage est saturé et le cache KV n'est rempli qu'à 3 %).
  Ensemble, c'est +1 à +1,6 au classement au plus.
- *Le saut ne peut venir que des appels par niveau* : la v4.40, la consigne d'action et la v4.42.
- *Parité jamais testée* : l'agent public tourne à la température 0,7, avec une sortie maximale de 12 288 jetons ; nous à 0,6, avec 8 192 puis 6 000.

**Prévision (20/10), en points de classement.**
- Facteurs classement/banc mesurés : S1 0,37 ; S4b 0,29 ; S4d 0,45 ; agent public ~0,6.
- Le top 200 demande 32,3 aujourd'hui, et sans doute 33 à 36 au 2/11. Il faut donc ~75 sur notre banc de 2 h au facteur 0,45, ou ~57 au facteur 0,6. Nous sommes à 32,07 (l74) ; l'agent public est à ~48-52.
- *Avec les seuls leviers d'organisation* (débit) : banc ~33-35, classement ~15-16 (rang ~1 650).
- *S6 ou S6b* (s'il passe) : centre ~16, plage 11-22, comme écrit avant.
- *Pour viser le top 1 000 (28,5) puis le top 200* :
  - il faut que les leviers de comportement (v4.40 à v4.42) rapprochent nos appels par niveau de ceux de l'agent public, soit +50 % de niveaux sur le banc ;
  - et que le facteur se maintienne.
  Les bras du 24/10 le diront.

**Le chef d'orchestre (v5.0 à v5.2, 20-21/10) et le bras l83o : protocole écrit AVANT l'essai.**
- *Pourquoi* : l'utilisateur fixe l'objectif à 100, pas à une optimisation autour de 20. Les correctifs de marge plafonnent vers 17-21 au classement, même s'ils marchent tous. Le seul mécanisme qui **multiplie** le score : un modèle du jeu EN CODE, exact, qui fait tomber les niveaux suivants en quelques appels et au plus court. L'agent public s'en approche à la main ; nous jamais (T0 : 0 portage sur 50).
- *Le mécanisme* (`FREUD_ORCHESTRE`) :
  - le modèle écrit `abstract(g)`, `step(état, action, row, col)`, `goal(état)` et, s'il le faut, `moves(état)` ;
  - après chaque appel, le code vérifie `step` sur toutes les transitions du niveau et dit les premiers écarts ;
  - il vérifie `goal` contre les données : vrai sur le plateau qui a gagné le niveau précédent, faux sur tous les états déjà vus ;
  - si tout tient, il cherche le plus court plan ; `run_plan()` le joue en contrôlant chaque pas ;
  - au niveau suivant, tout est revérifié et replanifié.
  Le code du modèle tourne sous cloche : il ne peut pas jouer, son temps est borné, et l'état est rendu intact.
- **l83o** = l79 + `FREUD_ORCHESTRE=1` + `FREUD_FLUX=0` (code h20), le 24/10 en tête de la première vague. Il est comparé à **l79**.
  - *Validité* : si le modèle n'écrit `abstract` et `step` que dans moins de 30 % des jeux, le forçage est inopérant, et on ne conclut rien sur le mécanisme.
  - *Processus* : jeux où le modèle est exact au moins une fois ; plans trouvés ; niveaux franchis par `run_plan()` ; médiane des appels par niveau franchi, à partir du 2e.
  - **Candidat** si les niveaux font au moins 1,2 fois ceux de l79, OU s'ils égalent au moins l79 avec 5 niveaux ou plus franchis par `run_plan()`.
  - **Rejeté** sous 90 % des niveaux de l79.
- *Prudence* : les soumissions sont en panne depuis le 19/10 (cinq « system error » de suite, cause non trouvée ; renvoi diagnostic de S4d en cours). Un garde-fou arrête les vagues du 24/10 dès qu'un bras tombe en erreur.

**Post-entraînement, point d'arrêt G1 (banc de Sonnet, `kaggle/sonde_lora/banc_lora.py`) : seuils écrits AVANT la mesure (24/10).**
- *Pourquoi ce banc* : ma sonde aurait buté sur l'indexeur d'attention clairsemée de transformers 5.16, une boucle Python par jeton dans les 12 couches d'attention (vérifié dans le code). Les scripts de Sonnet le vectorisent, et leur auto-test passe en local (45/45, vraie classe, modèle jouet).
- **Feu vert seulement si TOUT est tenu** (seuils de Sonnet, complétés par ceux de Kimi et d'Argon) :
  - audit : convention des zéros des experts COHÉRENTE ; RAM utilisable ≥ table n-grammes + 10 Gio ; somme des tenseurs = index ;
  - experts 4 bits : erreur relative du gradient d'entrée contre le calcul dense < 1e-2, et |moyenne / écart-type| des poids décodés < 0,1 ;
  - indexeur rapide identique à la référence ; noyau de l'attention linéaire `ok` contre le repli PyTorch ;
  - sur-apprentissage : la perte baisse franchement en 10 pas ;
  - mémoire : pic réservé ≤ 90 Gio à la longueur retenue (au moins 8 k jetons ; visée 12-16 k) ;
  - temps : ≤ 25 s par séquence de la longueur retenue (et ≥ 320 jetons/s à 8 k, seuil d'Argon).
- **Sinon** : un seul jour pour le plan B de Sonnet (experts empilés par couche, une déquantification groupée) si le seul manque est le temps ; tout autre manque, et le post-entraînement s'arrête.
- **Décision de l'utilisateur (24/10, 05 h 40)** : si G1 passe, l'entraînement passe EN PRIORITÉ sur le quota Kaggle, juste après le banc. Points de reprise atomiques toutes les 10 min (`latest.pt`, LoRA + AdamW + curseur + RNG), récupérables par `kaggle kernels output`, pour reprendre ailleurs (Colab) si la session ou le quota coupe.

**Post-entraînement (dossier n° 13) : les 5 jeux publics exclus de l'entraînement, figés AVANT tout lancement (24/10, graine 20261024, tirés parmi les 25)** : `cd82`, `ft09`, `lp85`, `sp80`, `vc33`. Ils ne fournissent aucun exemple d'entraînement ; ils servent à la validation (perte et niveaux, 2 passes), avec les 11 jeux de Skyfall comme test final.

**P0, S4d renotée à l'identique (24/10) : règle écrite AVANT le score.**
- *Pourquoi* : S4d (14,47, 18/10) n'a jamais été renotée. S7b (10,59) et S6d (10,84) font -25 %, et une autre équipe voit son notebook INCHANGÉ perdre ~25 % après le 18/10 (discussion 750981). Les quatre relecteurs du dossier n° 12 demandent ce renvoi.
- *Le notebook* : `soumission_v5/soumission_s4d` au caractère près (inchangé depuis dc761d4, code h11), poussé vers `freud-arc-soumission-2` (seuls l'identifiant et le titre changent) ; envoi par `kaggle/renote_s4d.py` (tâche « FREUD-ARC renote S4d »), dès qu'un banc du 24/10 libère sa place GPU.
- *Lecture* (seuils de Sonnet ; ceux de Kimi, GPT et Argon sont voisins : 11-12,4 et 11,8-13,2) :
  - **13,0 ou plus** : notre code est en cause ; on repart de S4d et on suit la bissection ;
  - **10,5 ou moins** : environnement et chance ; notre code est neutre, la ligne S6d/S7b reste la base ;
  - **entre les deux** : indécis ; on ne renvoie pas une deuxième fois pour trancher.

**Règle de la fin (19/10, confirmée par l'utilisateur sur le règlement) : DEUX soumissions finales.**
- *Principe* : sur Kaggle, la note finale est en général la meilleure des deux soumissions retenues, sur le classement PRIVÉ (les ~55 autres jeux cachés). La variance a donc une valeur d'option (Sonnet, C6).
- **Finaliste « sûre »** : la meilleure configuration mesurée, cohérente entre le banc et le classement.
- **Finaliste « pari »** : une variante dont les erreurs sont peu corrélées avec la première (un autre mécanisme, pas la même configuration renvoyée).
- **Le choix se fait sur l'estimation la plus probable de chaque version** (banc et lectures du classement combinés), jamais sur le meilleur score public observé : le classement public est bruité à ±25-30 % et ne porte pas sur les mêmes jeux que le final.

**Carte des leviers (18/10, après S4d = 14,47 ; l'utilisateur : « des choses qu'on n'explore pas assez »).**

Le score dépend de trois facteurs, plus un :
- les appels disponibles par jeu (débit) ;
- les niveaux franchis par appel (rendement) ;
- l'endroit où vont les appels (allocation) ;
- l'efficacité en actions, déjà proche du plafond (1,05-1,08 sur 1,15) : ce n'est pas un levier.

Audit de l74 (`analyse/audit_appels.py`) :
- **33 % des appels et 41 % du temps vont à des niveaux jamais franchis** : 20 niveaux, médiane 35 appels, ka59 n6 en prend 112 ;
- un niveau franchi l'est en 14-15 appels en médiane (56 sur 81 en moins de 20) ;
- la chance de franchir dans les 10 appels suivants, sur l71-l74 (385 niveaux) : 17 % de 0 à 10 appels, **34-35 % de 10 à 30**, **15 % après 40** ;
- `check` et `plan` : 5 programmes sur 2 328 ; sonde groupée (boucle d'actions) : 41 ; un appel sur deux sans action ;
- UNDO : 0,8 % des actions, ce n'est pas un problème.

| levier | exploré ? | ce qu'on sait | mesure proposée |
|---|---|---|---|
| défauts du harnais (autopsie différentielle) | oui, **payant** | S4d +84 % | v4.36 au banc D |
| **allocation : 41 % du temps sur des niveaux jamais franchis** | non | rendement divisé par deux après 30-40 appels (difficulté mêlée) | banc D (départs à neuf) ; essai de 2 h « départ à neuf » |
| départ à neuf d'un niveau enlisé (H6) | une fois | un seul essai contre un autre (l70, l67a), indice faible | banc D |
| débit : 10 places et 128 k contre 20 places et 64 k | non, avec ce harnais | l58a 4 336 appels en 2 h ; l74 2 346 | essai de 2 h |
| quantification : NVFP4 (FP4 natif de la carte), FP8PLE (mêmes poids) | non | sur Kaggle depuis le 12-15/10 | test de débit court, si le moteur suit |
| le modèle | le 12-13/10, harnais primitif | Qwen3.8-Flash-Next ×4 sur les autres | pas de candidat plus fort connu en 96 Go |
| échantillonnage (température 0,6) | non | réglage recommandé par Qwen | banc D |
| connaissances du domaine dans la consigne | non | Tufa : « nous avons dû encoder beaucoup de connaissances » | banc D, niveaux retenus |
| sonde groupée en début de niveau | non | 2 % des programmes ; l'agent public le fait | banc D |
| plusieurs hypothèses ou tirages en parallèle aux moments clés | non | 10 requêtes de front possibles | banc D |
| ablation du paquet de S4d (quels réglages comptent, lesquels nuisent) | non | ~15 options passées en bloc | banc D, une option à la fois |
| sur-ajustement des aides de perception de l74 | non | la vue en lettres devait passer le proxy métamorphique | 50 min de GPU |
| recherche dans un modèle vérifié | oui | apprenant à 12 % (seuil 20 %) | abandonnée |
| apprentissage d'un jeu à l'autre | non | aucune trace ; Sonnet sceptique | — |
| post-entraînement | non | impossible sur 96 Go pour ce modèle | écarté |

**Relecture n° 8 (Argon, Sonnet), vérifiée sur nos journaux avant toute décision (18/10).** Le détail est au journal (avis externes) ; `analyse/verifie_relecture_n8.py`.
- *Confirmé* :
  - le refus à 3 appels sans action coûte : 155 refus (6,6 % des appels de l74), dont 64 juste après un appel en erreur ;
  - les appels longs ne paient pas : à 6 000 jetons ou plus, 8 % des appels mais **36 % du temps d'appel**, et 2 niveaux franchis sur 76 ; à 8 000 ou plus, aucun ;
  - `frames()` rendait l'animation PRÉCÉDENTE après une animation de plus de 40 images ;
  - le coup gagnant n'était pas décrit.
- *Réfuté* :
  - « H n'est pas chronologique » : c'est la mort qui rompt la chaîne ;
  - « tour coupé à la 1re action » : faux, jusqu'à 40 actions par appel ;
  - « l'ordonnanceur ne pondère pas par le rang » : faux ;
  - « l'agent public ferait 18-20 au classement » : faux, il fait 28-31,5.
- *Écarté sur nos données* : le redémarrage à froid après 20 appels (H6, H1 et H8 ont été rejetés).
- *Notre dossier se trompait* : lp85 n8 était une victoire au 40e appel.

**v4.36 (code h12, b9a5685) : les correctifs vérifiés, chacun derrière une option, testés sur des situations rejouées** (`analyse/test_v436.py`, tout passe ; v4.34, la purge et la fenêtre sans régression).
- `FREUD_ANIM_LONGUE` (animations longues gardées) ;
- `FREUD_COUP_GAGNANT` ;
- `FREUD_H_MORT` ;
- `FREUD_CLIGNOTE` (le clic refusé de r11l) ;
- `FREUD_AGIR_ERREURS=0` ;
- `FREUD_PLAFOND` (il existait déjà) ;
- `FREUD_JOURNAL_CODE` (journal complet : code entier, état du REPL à chaque niveau).

**Banc D, le banc différentiel des niveaux bloquants : protocole écrit AVANT l'essai (18/10, 11 h 30 UTC).**
- *Ce qu'il mesure* : la configuration l75 contre l74, sur les niveaux qui nous bloquent, avec des tentatives répétées (la méthode que proposent les deux relecteurs). Un essai de 2 h ne voit que des écarts de ~30 %.
- *Les niveaux* (`analyse/banc_d.py`, `kaggle/banc_d/banc.json`) :
  - les 14 niveaux que l'agent public franchit et l74 non, 3 tentatives chacun ;
  - dont 5 de **développement**, dont nous avons lu les traces : cn04 n2, r11l n2, s5i5 n3, sb26 n5, tr87 n2 ;
  - et 9 **retenus**, jamais lus : bp35 n1, dc22 n2, g50t n2, ls20 n2, sk48 n1, sp80 n4, tn36 n2, tu93 n6, wa30 n3 ;
  - 4 témoins que l74 et l'agent public franchissent (ar25 n3, cd82 n4, re86 n3, sc25 n4), 2 tentatives chacun.
- *Une tentative* :
  - une copie renommée du jeu rejoue le préfixe de gestes de l74 (rejeu exact, 2 321/2 321 appels ; répétition locale de bout en bout passée, morts comprises) ;
  - elle reprend les notes et fonctions reconstituées du code des appels précédents (notes littérales seulement), puis joue le niveau jusqu'à le franchir ou jusqu'à 20 appels ;
  - la conversation repart à neuf, comme après une compaction ; c'est pareil pour les deux bras.
- *Les bras* (deux notebooks en parallèle, garde-fou de 55 min de jeu, ~1 h chacun ; ~2 h des ~2,5 h restantes jusqu'au 24/10) :
  - **d0** : les réglages de l74, code h12, options v4.36 coupées ;
  - **d1** = d0 + `FREUD_ANIM_LONGUE`, `FREUD_COUP_GAGNANT`, `FREUD_H_MORT`, `FREUD_CLIGNOTE`, `FREUD_AGIR=5` (au lieu de 3), `FREUD_AGIR_ERREURS=0`, `FREUD_PLAFOND=6000`.
- *Critère primaire* : le taux de réussite sur les 14 bloquants, écart apparié par niveau (d1 − d0), intervalle bootstrap à 90 % sur les niveaux (`analyse/compare_banc_d.py`).
  - **d1 meilleur** si la borne basse est au-dessus de 0 ;
  - **d1 moins bon** si la borne haute est sous 0, ou si les témoins perdent au moins 3 tentatives sur 8 par rapport à d0 ;
  - sinon : **non départagés**.
  - Les **retenus** sont lus à part : un gain limité aux niveaux de développement signale un sur-ajustement.
- *Processus attendus pour d1* : moins de refus, moins d'appels de 6 000 jetons ou plus, des réponses forcées, des FLASHED et des coups gagnants décrits, moins d'appels par réussite.
- *Limites* :
  - avec 3 tentatives, le banc ne voit que des écarts d'environ 20 points ;
  - « non départagés » ne prouve pas l'absence d'effet ;
  - le banc mesure des départs à froid sur des niveaux profonds, avec des notes partielles.

**Banc D, résultat (18/10, 17 h 02 UTC) : PLANCHER, non départagés ; le banc v1 ne trie pas les leviers.**
- *Réussites* :
  - bloquants : d0 1/42 (tu93 n6), d1 0/42 ;
  - témoins : d0 2/8 (re86 n3), d1 1/8 ;
  - l74 franchissait ces témoins en 19-22 appels, avec sa conversation.
- *Selon la règle* : borne haute 0 (pas sous 0), témoins −1 tentative (moins de 3) → **non départagés**.
- *Mécanique vérifiée* : toutes les copies sont au bon niveau ; le rejeu passe par la vraie passerelle.
- *Processus de d1, conformes au mécanisme* : 26 refus contre 93 (−72 %), 2 appels de 6 000 jetons ou plus contre 45, 12 NameError contre 18, 60 rapports FLASHED.
- *Ce qui produit le plancher* :
  - la tentative repart sans la conversation des niveaux précédents, avec des notes reconstituées partielles (ar25 n3 : une seule note) ;
  - l'agent réapprend le jeu (« UP déplace la ligne pointillée… LEFT ne fait rien ») et n'a plus d'appels pour le niveau.
- *La leçon, qui vaut plus que le banc* :
  - **ce que la conversation porte vaut plus qu'un niveau** : un départ à neuf sur un niveau profond est presque sans espoir en 20 appels ;
  - c'est la 4e preuve contre le redémarrage à froid proposé par les relecteurs (après H1, H6, H8) ;
  - la chute du rendement après 30-40 appels tient donc surtout à la difficulté, pas à un contexte encombré qu'un redémarrage effacerait ;
  - à l'inverse, **ce qui survit aux compactions** devient un levier : 68 compactions dans l74, chacune est un départ à neuf partiel.
- *Banc D v2* :
  - journaliser la conversation (texte, sans images) au début de chaque niveau dans les prochains essais ;
  - le banc la restaure exactement, avec le jeu (rejeu) et le REPL (état journalisé, `FREUD_JOURNAL_CODE`) ;
  - source : un essai de 2 h avec ce journal, par exemple l75 sur le banc de 2 h, qui mesure aussi l75.

**Règle du GPU, écrite AVANT le score de S4d.**
- **S4d à 8,5 ou plus** (le gain établi du banc n'est pas démenti) : le banc D part aussitôt.
- **S4d sous 8,5** : pas de banc D. On propose à l'utilisateur la répétition à 110 jeux avec le vrai modèle et la configuration de S4d. Elle n'a jamais été faite, et un gain établi qui ne passe pas désigne l'échelle ou les jeux cachés.

**Mécanisme « modèle du monde vérifié → recherche » (Argon B, Sonnet M5) : test préalable sans GPU, ABANDONNÉ (18/10).** Sur les 14 niveaux bloquants, l'apprenant ajusté en ligne prédit exactement 12 % des transitions (5/42 sur les trois premières, 83/680 en tout ; « rien ne change » : 6 %). C'est sous le seuil de 20 % fixé par Sonnet avant le test. Le pont vers la recherche n'aurait presque jamais de modèle exact à exploiter.

**Envoi du 19/10 : proposition, soumise au go de l'utilisateur.**
- **d1 pas moins bon** (borne haute ≥ 0, témoins tenus) : **S5 = l75** (S4d + les options de d1), après répétition du notebook de soumission.
- **d1 moins bon** : S5 = S4d renvoyée telle quelle, pour mesurer le bruit du classement (Sonnet).
- **Banc non lancé** : on décide avec l'utilisateur.

**l73 = l72 + vue du plateau en lettres, protocole écrit AVANT l'essai (18/10, 00 h 03 UTC ; lancé à 00 h 04)**
- *Pourquoi* : sur cn04 (appel 68) et ls20 (appel 70), notre modèle s'est trompé de colonnes en lisant l'en-tête à deux lignes de chiffres et les cases en hexadécimal. La vue en lettres (initiales de nos noms de couleurs : W, R, L, G…) a une légende en clair et des repères de colonnes tous les 5 et 10 (`FREUD_VUE_LETTRES`, code h10, d7756f6, test 17/17). C'est une aide de perception : elle devra **aussi** passer le proxy métamorphique, où les couleurs sont permutées.
- *Le bras* : l72 + `FREUD_VUE_LETTRES=1`, lancé **en même temps** que l72. Les deux voient les mêmes conditions de serveur ; l'écart l73 − l72 mesure la vue seule.
- *Décision* : la vue est retenue si l73 ≥ l72 en niveaux ET si le proxy métamorphique la confirme (un bras perturbé de 50 min, plus tard). Sinon, elle est écartée.

**H11 « grande mémoire », résultat (l71, 17/10, 10 h 10 UTC) : le meilleur score mesuré, mais pas établi selon la règle stricte.**

| 2 h, 25 jeux | l58a (S1) | l71 (S1 + grande mémoire) |
|---|---|---|
| niveaux | 65 | **69** |
| score | 21,46 | **26,93** (+25 %) |
| appels | 4 336 | 3 107 (−28 %) |
| niveaux pour 100 appels | 1,50 | **2,22** (+48 %) |
| compactions | 213 | **62** |
| contexte médian / 90e centile | 24 k / 43 k | 42 k / 88 k |
| rendement 0-39, 40-79, 80-119, 120+ | 1,93, 1,05, 0,87, 0 | 2,78, 0,72, 0,40, 0,35 |
| part en 2e moitié | 29 % | 29 % |

- *Écart apparié* : +4 niveaux, intervalle à 90 % de −14 à +21 ; mieux sur 10 jeux, moins bien sur 6. Il **n'exclut pas zéro** : selon la règle écrite avant, c'est une indication, pas un candidat établi.
- *Ce que montre le mécanisme* : la mémoire fait ce qu'on attendait. Il y a 3,4 fois moins de compactions, un meilleur départ sur chaque niveau, et 48 % de niveaux de plus par appel. C'est le premier changement de la série qui va dans le sens de la solution publique.
- *Ce qui ne bouge pas* : la part en 2e moitié (29 %). L'endurance reste à gagner.
- *Robustesse* : c'est un changement de configuration, sans aide de perception. Le proxy métamorphique (ci-dessous) montre que la configuration S1 tient (0,98), alors que les aides de S2 s'effondrent.

**Proxy métamorphique, résultat (17/10, 10 h-18 h UTC) : VALIDE. Il retrouve l'ordre du classement.**

| agent, 50 min | score perturbé / original | niveaux perturbés / originaux | classement |
|---|---|---|---|
| solution publique | **1,10** (19,4 / 17,6) | 1,02 (55 / 54) | ~29,5 |
| S1 (m58a, contre v57a et v58a) | **0,98** (11,1 / 11,3) | 0,91 (43 / 47,5) | 7,88 |
| S2 (m58b, contre v58b) | **0,65** (10,0 / 15,35) | 0,82 (40 / 49) | 5,86 |

- *Validité* : l'ordre publique > S1 > S2 est exactement celui du classement. Le proxy est donc retenu comme critère de sélection, à côté du classement.
- *Ce qu'il explique* : **les aides de perception de S2 (image ×10, image de différence, image de la mort) étaient sur-ajustées à nos 25 jeux.** Elles perdent 35 % du score dès que les couleurs sont permutées et le plateau tourné, ce qui explique la chute de S2 au classement (5,86 contre 7,88). La solution publique, elle, ne perd rien.
- *Règle désormais* : tout changement de perception doit garder son gain sur les jeux perturbés.

**l70 (S1 + H7 seul), résultat (17/10, 08 h 12 UTC) : H7 non retenu ; H6 écarté.**
- *Résultat* : 64 niveaux contre 65, score 20,67 contre 21,46 ; écart apparié −1 (intervalle −17 à +13).
- *Rendement avant 40 appels sur un niveau* : 1,92 contre 1,93. **Le signal de l67a (2,44) ne se réplique pas** : c'était du bruit. Selon la règle, H7 n'entre pas dans la candidate.
- *De 40 à 79 appels* : l70 rend 1,52, contre 0,68 pour l67a. Selon la règle, **H6 (la relance) est écarté**.
- *Bilan de la nuit côté agent* : H6, H7, H8 et le plafond ne battent pas S1. S1 (l58a) reste la base. La seule piste encore ouverte est la mémoire (l71, en cours).

**Plafond de réflexion, résultat (l69, 17/10, 07 h 36 UTC) : REJETÉ selon la règle.** 61 niveaux contre 65 pour l58a, score 17,62 contre 21,46 ; écart apparié −4 (intervalle −20 à +10). Il fait 6 % d'appels de plus (4 593 contre 4 336), alors qu'il en fallait 15 % ; sortie médiane 456 jetons. Couper la réflexion ne rend pas assez de temps pour compenser ce qu'elle perd. C'est cohérent avec les traces publiques (~1 850 jetons écrits par appel).

**H11, « grande mémoire », protocole écrit AVANT l'essai (17/10, 06 h 15).**
- *Ce qu'on a lu dans les traces publiques (rien repris)* : leur contexte est **long** (17 tours utilisateur et 24 réponses avec leur réflexion à l'étape 20, ~85 000 jetons). Leur serveur ne sert que **10 requêtes de front** (60 états Mamba, cache de 1,01 M jetons), contre 20 chez nous (110 états, 803 k).
- *Ce que disent nos propres mesures* :
  - H1 et H8 rejetés : moins de conversation, c'est moins de niveaux ;
  - le rendement est plus haut avec un contexte de 30 à 45 k jetons (3,2 pour 100 appels) qu'avec moins de 15 k (1,1) ;
  - il baisse à chaque compaction (2,7, puis 2,0, puis 1,3).
  - L'hypothèse inverse de la relecture n° 6 : **plus de mémoire, pas moins**.
- *Taille de leur contexte, mesurée* (124 relevés dans leurs traces) : médiane **55 000 jetons**, 90e centile 85 000, maximum 118 000. Chez nous (l58a) : médiane 24 500, 90e centile 43 000.
- *Le bras* : **l71** = réglages de l58a (S1, code h7), avec un serveur à 10 requêtes et 60 états Mamba, `FREUD_PLACES=10` et `FREUD_CONTEXTE=131072` (compaction vers 105 k au lieu de 52 k). 2 h, 25 jeux. C'est un essai de configuration pure, sans code nouveau.
- *Mesures* : niveaux et score ; compactions (l58a : 213) ; appels (l58a : 4 336) ; rendement par ancienneté ; part en 2e moitié.
- *Décision* :
  - **candidat au classement** si l'écart apparié avec l58a est positif ET que son intervalle à 90 % exclut zéro ;
  - **rejeté** sous 85 % des niveaux de l58a (55) ;
  - entre les deux : indication seulement.

**H8, résultat (l68, 17/10, 05 h 48 UTC) : REJETÉ selon la règle.**
- *Résultat* : **26 niveaux contre 65** pour l58a, score 3,37. Écart apparié −39, intervalle à 90 % de −57 à −22 ; moins bien sur 16 jeux, mieux sur 2.
- *Mécanisme* :
  - le contexte est bien borné (9 200 jetons en médiane contre 24 500), sans aucune compaction, avec autant d'appels (4 459) ;
  - mais le rendement s'effondre **dès le début d'un niveau** : 0,82 niveau pour 100 appels avant 40 appels, contre 1,93 ;
  - le modèle oublie ce qu'il a fait plus de 4 appels plus tôt : 83 `NameError` contre 0, et 2 conclusions d'étape contre 29.
- *Pas de défaut de plomberie* : aucune trace d'erreur dans le cadre, des fins d'appel normales, un raisonnement cohérent.
- *Leçon, deuxième fois après H1* : **pour Qwen dans notre harnais, la conversation est la mémoire de travail.** Les registres du code ne la remplacent pas. La solution publique repart bien de zéro à chaque tour, mais sa compréhension vit dans des **fonctions** (les variables y sont effacées) et dans un historique interrogeable, avec un prompt qui pousse à coder le modèle du monde. Ce n'est pas l'absence de conversation qui la rend endurante.
- *Décision* : S4 (S1 + H8) n'est pas envoyée. Le créneau de soumission du 17/10 reste vide (S3 et S4 refusées par leurs règles).

**Pourquoi elle tient sur la durée : lecture de ses traces à 2 h (17/10, 05 h 30 ; lues et mesurées, rien repris).**

| sur 2 h, 25 jeux | solution publique | notre S1 (l58a) |
|---|---|---|
| appels au modèle | 2 311 | 4 336 |
| niveaux | 109 | 65 |
| **appels par niveau franchi** | **21** (médiane : 5 tours) | **67** |
| jetons écrits par appel | ~1 850 en moyenne | 798 en médiane |
| jetons générés en tout | 4,3 M | du même ordre |

- *Ce qui frappe* :
  - Même modèle, même calcul, mais **3 fois plus de niveaux par appel**, et ce rendement ne s'effondre pas avec l'ancienneté sur le niveau.
  - Elle écrit davantage par appel : ce n'est pas la longueur de la réflexion qui coûte, c'est ce qu'elle produit. La piste du plafond de réflexion (l69) va donc peut-être dans le mauvais sens pour cette architecture ; on la mesure quand même.
- *Son architecture, relue* (déjà notée en E41) :
  - chaque tour repart d'un contexte neuf, compte 1,45 appel en moyenne, et finit par des actions ;
  - les variables Python sont effacées entre deux appels, et **seules les fonctions survivent**, ce qui pousse le modèle à mettre sa compréhension dans du code ;
  - l'historique et les transitions sont interrogeables en Python ;
  - les différences sont calculées par objet (déplacé, tourné, apparu) ;
  - le prompt insiste pour chercher (BFS) dès que la mécanique est comprise.
- *Ce que ça dit de H1 (rejeté le 15/10)* : la forme « tour neuf » n'était pas fausse. Notre version a échoué parce que le modèle y reconstruisait tout à partir d'un résumé. Chez elle, la compréhension vit dans les fonctions et l'historique interrogeable. **H8 (fenêtre glissante) en est notre version intermédiaire.** Son résultat décidera de la suite : un « tour neuf » de notre facture, avec nos outils, nos fonctions conservées et l'historique en Python, ou d'autres pistes.

**l70 = S1 + H7 seul (sans H6), protocole écrit AVANT l'essai (17/10, 05 h 40).**
- *La question* : le gain de l67a avant 40 appels sur un niveau (2,44 contre 1,93 niveaux pour 100 appels) vient-il de H7 ? Et la perte après 40 appels vient-elle de la relance (H6) ?
- *Le bras* : réglages de l58a + `FREUD_JAUGE_MINCE=1`, `FREUD_ANALYSE=1`, code h7, 2 h.
- *Décision* :
  - **H7 entre dans la candidate** si l70 fait au moins autant de niveaux que l58a (65) ET si son rendement avant 40 appels dépasse celui de l58a (1,93). C'est la réplication du signal de l67a, la seule lecture qu'un essai unique permet.
  - **H6 est écarté** si l70 rend plus que l67a après 40 appels (0,68 de 40 à 79).
  - Sinon : non tranché.

**Proxy métamorphique de G, protocole écrit AVANT tout essai (17/10, 05 h 15) ; lancé seulement si l'étalonnage le désigne.**
- *L'idée (Sonnet, Argon)* : une aide générale doit rapporter autant sur des jeux perturbés que sur les originaux. Les copies sont isomorphes (`analyse/jeux_perturbes.py`, test 26/26).
- *Les essais, 50 min chacun, comparés à leurs scores connus sur les originaux* :
  - **rep-m58a** : S1, contre v57a et v58a, ~11,7 ;
  - **rep-m58b** : S2, contre v58b, 15,35 ;
  - **mesure-franzen-meta** : la solution publique, contre 15,88.
- *Validité* : le proxy, c'est-à-dire le rapport score perturbé / score original, doit retrouver l'ordre du classement : **publique > S1 > S2**. Sinon, il ne sert pas à choisir.
- *S'il est valide*, il devient le critère de sélection, à côté du classement. Toute aide de perception doit garder son gain sur les jeux perturbés.

**Puissance de nos comparaisons, note écrite AVANT les résultats de la nuit (17/10, 04 h 10 ; `analyse/compare_endurance.py`).**
- *La mesure* : v57a et v58a ont la même configuration. Leur écart de niveaux, apparié par jeu, vaut −1, avec un intervalle bootstrap à 90 % sur les jeux de **−16 à +12**. Pour v58b contre v58a : +1, intervalle −16 à +17.
- *Ce que ça veut dire* : un essai par bras sur 25 jeux ne voit que des effets d'environ 30 % ou plus. Le critère « +10 % de niveaux » des protocoles l67a, l68 et l69 est **dans le bruit**.
- *Lecture adoptée* :
  - un « oui » selon le critère n'est qu'une **indication** ; il devient un résultat si l'intervalle apparié exclut zéro, ou si le classement le confirme ;
  - un rejet (moins de 85 % des niveaux du témoin) reste un signal plus net ;
  - la soumission quotidienne (55 jeux × 8 h, ~200 niveaux) est notre mesure la plus précise.
- *Ce qui ne change pas* : l'envoi automatique de S3 garde les critères du go conditionnel de l'utilisateur (16/10).

**H8, la fenêtre glissante (v4.32, `FREUD_FENETRE=K`), protocole écrit AVANT l'essai (17/10, 04 h).**
- *Le mécanisme* : à chaque appel, le code reconstruit le contexte. Il contient la consigne, puis un message de registres composé maintenant : statut, image du plateau courant, effets des actions, avatar, notes du modèle, ses fonctions, ses 6 dernières conclusions d'étape, la consigne de l'étape (relance, manuel). Viennent ensuite les K derniers appels du modèle, avec leur réflexion (6 000 derniers caractères chacun), leur programme et leur sortie. Il n'y a plus de compaction ; la mémoire du modèle, ce sont ses notes et ses fonctions.
- *Ce qui le distingue de H1 (rejeté)* : H1 repartait à chaque étape d'un résumé, et le modèle re-déduisait tout (4 549 jetons au 1er appel d'étape). Ici, il voit toujours ses K derniers appels : il reprend au milieu de sa tâche.
- *Tests* : `analyse/test_fenetre.py`, 18/18. Forme du contexte, au plus K appels chacun avec sa réponse, réflexion rendue, notes et conclusions dans les registres, aucune compaction en 100 appels, contexte borné, relance sans compaction annoncée ; sans l'option, rien ne change. Les 11 suites du harnais passent.
- *Le bras* : **l68** = réglages de l58a (S1) + `FREUD_FENETRE=4`, 25 jeux, 2 h, code `freud-arc-code-h8`. Comparé à l58a.
- *Processus* :
  - (a) contexte borné : jetons d'entrée médians ≤ 18 000 (S1 : ~23 000) ;
  - (b) pas de coût de reconstruction : sortie médiane du 1er appel de chaque étape ≤ 2 000 jetons ;
  - (c) endurance : au moins 40 % des niveaux franchis dans la 2e moitié des appels.
- *Résultat et décision* :
  - **au moins 10 % de niveaux de plus que l58a** et (c) tenu : H8 entre dans la candidate ;
  - **moins de 85 % des niveaux de l58a** : H8 est rejeté ;
  - entre les deux : non tranché, et on regarde le rendement par tranche d'ancienneté.
  - Garde-fou : sortie médiane par appel ≤ 2 000 jetons.

**Plafond de réflexion (`FREUD_PLAFOND`, v4.4, déjà dans le code), protocole écrit AVANT l'essai (17/10, 04 h).**
- *Pourquoi* : les appels de plus de 2 000 jetons font 62 % des jetons générés (E56). Argon recommande 1 600, et le banc C montre que Qwen ne conclut pas seul un long raisonnement. v4.6b (plafond 3 000, autre modèle) n'avait rien gagné.
- *Le bras* : **l69** = réglages de l58a + `FREUD_PLAFOND=2500`. Les deux premiers appels d'un niveau ont droit à 7 500 jetons. Une réflexion coupée donne une réponse forcée sans réflexion. 2 h, comparé à l58a.
- *Processus* : au moins 15 % d'appels de plus que l58a (le temps rendu). Le nombre de réponses forcées est rapporté.
- *Décision* : au moins 10 % de niveaux de plus, il entre dans la candidate ; moins de niveaux que l58a, il est rejeté ; entre les deux, non tranché.

**Étude des raisonneurs de pointe : résultats (16/10, idée de l'utilisateur ; réponses recueillies par lui le 15/10 au soir).**
- *Protocole* : 4 jeux du banc de synthèse (ls20, tu93, ft09, sb26), couleurs permutées et actions renommées, 40 transitions données en texte. Chaque IA rend un `predict`, jugé sur 20 transitions cachées par **le même juge que Qwen** (`analyse/juge_raisonneurs.py`). Une conversation neuve par test.
- *Résultats (coups cachés exacts, sur 20 ; historique 40/40 partout)* :

  | IA | T1 ls20 | T2 tu93 | T3 ft09 | T4 sb26 | total |
  |---|---|---|---|---|---|
  | Sonnet | 19 | 20 | **20** | **20** | **79/80** |
  | Gemini Argon | 18 | 20 | **20** | **20*** | **78/80** |
  | Kimi | 18 | 18 | — | — | 36/40 |
  | Qwen, notre modèle (bancs A/B) | 19 | 11-17 | **0** | **0** | ~36/80 |

  \* Argon T4 : une ligne avait une espace d'indentation en trop (11 au lieu de 10). Corrigée, et seulement elle : c'est un défaut de transcription, pas de logique. Fichier `…_indentation-corrigee.txt`.
- *Comment* :
  - **Argon n'a exécuté aucun code** (raisonnement seul).
  - **Sonnet a exécuté Python** : analyse du journal, recherche exhaustive des clics cachés dans les entrées « game over », 210 000 vérifications synthétiques, plus court chemin vers le but. Sur T4, son premier essai avait échoué par une erreur d'extraction ; le second a réussi.
  - Kimi s'est arrêté à T2, faute de quota d'utilisation.
- *Ce que ça prouve* : 40 transitions prises au hasard **contiennent assez d'information** pour retrouver la règle exacte des 4 jeux, y compris ceux où Qwen fait 0. Le verrou est la manière de les exploiter, pas les données.
- *La méthode commune* (tâches 4 et 5 des deux réponses) :
  1. **Analyse de scène à zéro action** : panneaux statiques (consigne ou modèle à reproduire), zone active, jauge ; granularité (blocs 4×4, tuiles 6×6).
  2. **Quelles cases changent un jour**, et l'histogramme des tailles de changement, décomposé en pièces (bloc = 16, anneau = 20, compteur = 1).
  3. **Coût de chaque action sur la jauge** : les actions gratuites (sélectionner) sont des sondes sans frais.
  4. **Règles selon l'état** : chaque action classée selon l'état (sélection en cours ? cible occupée ?), avec les cas pour et contre comptés, et l'hypothèse rivale la plus simple rejetée par une entrée précise.
  5. **Le but vient du panneau de référence**, par analogie entre panneaux, puis plus court chemin.
  6. **Au niveau suivant** : analyse à zéro action, 1 ou 2 sondes gratuites sur ce qui est nouveau, puis jeu direct.
- *Ce qu'on en fait (notre ingénierie)* : les étapes 1 à 4 sont **calculables par le code**. Le harnais les fera et les donnera au modèle, au lieu d'espérer qu'il les fasse : c'est la leçon de v57b, H4 et H1. Ce sera H7, « l'analyse de la scène et la table des effets par état ».
- *Mesure à faire d'abord (banc C)* : Qwen sur les **mêmes** paquets texte, une réponse, réflexion longue. Il dira si l'écart vient de la représentation (le journal en texte) ou du modèle.

**Pourquoi notre banc nous trompe : enquête du 15/10 (CPU seulement, journaux des bras et transcripts publics).**
- *Hypothèse « échelle » (le cache) : RÉFUTÉE par le calcul, avant l'essai e110.*
  - Régression de la durée d'un appel (6 536 appels) : 0,9 s, plus 0,0185 s par jeton écrit (54 jetons/s), plus **0,00007 s par jeton recalculé** (15 000 jetons/s).
  - Nos étapes font 11,8 appels en moyenne.
  - Si chaque début d'étape recalculait tout son contexte (22 000 jetons), il en coûterait **0,2 % du temps**.
  - L'essai e110 n'est donc pas lancé pour cette raison. Il garde un intérêt de répétition à l'échelle, à moindre priorité.
- *Ce qui sépare vraiment notre agent de la solution publique : l'ESSOUFFLEMENT.*

  | agent | niveaux franchis, 1re moitié des appels | 2e moitié | part en 2e moitié |
  |---|---|---|---|
  | solution publique | 27 | 27 | **50 %** |
  | v57a | 29 | 18 | 38 % |
  | v58a | 29 | 17 | 37 % |
  | v58b | 36 | 12 | **25 %** |

  Son rendement est constant ; le nôtre s'effondre au fil de la partie. En soumission, chaque jeu reçoit environ 2,3 fois plus d'appels que sur notre banc (110 jeux, 20 places, 8 h, contre 25 jeux en 50 min). Elle convertit ce temps en niveaux (facteur ~1,9), nous presque pas (~0,67). **Notre banc de 50 min mesure un démarrage, pas une endurance.**
- *Où l'agent s'enlise* (v57a, v58a, v58b, niveaux franchis pour 100 appels) :
  - selon l'ancienneté sur le niveau : 2,3 avant 40 appels, 1,5 de 40 à 79, **0 au-delà de 80** ;
  - selon les compactions déjà subies dans le niveau : 2,7 sans, 2,0 après une, **1,3 après deux ou plus** ;
  - selon la taille du contexte : 1,1 sous 15 000 jetons, **3,2 entre 30 000 et 45 000**. Le contexte long n'est pas en cause : il contient ce que l'agent a appris, et la compaction le lui retire.
  - Les niveaux longs sont aussi les plus durs : ancienneté et difficulté sont mêlées.
- *Ce qui change dans notre méthode* :
  1. Le banc rapporte désormais la **part des niveaux en 2e moitié** et le rendement par tranche d'ancienneté.
  2. Les décisions qui visent le classement se prennent sur des parties de la **durée réelle par jeu** (~200 appels par jeu, soit ~2 h pour 25 jeux), ou au classement lui-même.
  3. Prochaine piste, **H6 « relance au point mort »**, déclenchée par le code et non par la consigne. Après 40 appels sur un niveau sans le franchir, puis tous les 30 : époque neuve et inventaire des hypothèses, avant que l'agent ne s'enlise.

**Prévision enregistrée AVANT le score de S2 (v58b, envoi le 16/10 à 02 h 03).** v58b démarre plus fort (36 niveaux en 1re moitié contre 29) mais s'essouffle davantage (25 % en 2e moitié contre 37-38 %). Sur l'horizon long de la compétition, son avance de banc (15,35 contre ~11,7) devrait fondre. Prévision : **6 à 11, centre ~8-9**, contre 7,88 pour S1.
- S2 à 12 ou plus : le démarrage fort l'emporte, et la perception se transpose.
- S2 à 7 ou moins : l'essoufflement domine.

**v60, résultat (Colab, 15/10, 06 h 09) : REJETÉ selon la règle ; H4 réfuté.** Résultats : `resultats_colab/bras_4/v60/`.
- *Résultat* : 44 niveaux, score 10,77 (v58b : 49 et 15,35 ; témoins : 47-48). Mieux sur 5 jeux, moins bien sur 8 (p = 0,58). Le critère d'au moins 42 niveaux est tenu.
- *Processus* :
  - un `predict` n'est tenu que dans **1 jeu sur 25**, avec 47 appels vérifiés, dont 2 exacts. Il en fallait la moitié ;
  - la médiane des appels par niveau de rang 2 et plus est de 17, contre 15 pour v58b, au lieu de baisser.
- *Garde-fou* : 1 368 jetons écrits par appel en médiane. Pas d'emballement de la réflexion.
- *Leçon, troisième occurrence* : **une consigne ne change pas le comportement du modèle.** C'était déjà le cas de v57b (« un appel ») et du constat du 14/10 (`check`/`plan` presque jamais appelés). Ce qui a marché jusqu'ici est mécanique ou informationnel, du côté du code :
  - le cache (+43 % de jetons) ;
  - les animations (+67 % de niveaux) ;
  - les places de front ;
  - la perception (v58b, à confirmer).

  Prochaines pistes, donc du côté du code : le **débit** (plus de requêtes de front), le **transfert déclenché par le code** (le code rejoue lui-même la fonction qui a résolu le niveau précédent au début du suivant), et l'information qui manque au modèle sur les jeux où il reste au niveau 0.

**v60 révisé (15/10, nuit, AVANT tout calcul) : H3 + H4 sur la base v58b, sans H1.** Le protocole écrit plus haut prenait v59 pour base ; H1 étant rejeté, v60 = v58b + `FREUD_NOUVEAU` + `FREUD_SURPRISE`, sans étape sans état ni fonctions annoncées, pour isoler H3 et H4. Il est comparé à v58b et aux témoins (47-49 niveaux).
- *Processus* : un `predict` est tenu dans au moins la moitié des jeux ; la médiane des appels par niveau franchi de rang 2 et plus est inférieure à celle de v58b.
- *Résultat* : au moins 42 niveaux.
- *Décision* : comme avant.
- *Garde-fou nouveau, tiré de H1* : la sortie médiane par appel ne doit pas dépasser 2 000 jetons. La consigne de H4 pourrait pousser le modèle à trop réfléchir, comme H1.

**H3 + H4 (v4.29), « the real test of intelligence begins when the problem changes » : bras v60, protocole écrit avant l'essai (15/10, nuit).**
- *H3* (`FREUD_NOUVEAU`) : au premier appel d'un niveau neuf, le code dit ce qui est nouveau par rapport aux niveaux précédents, c'est-à-dire les couleurs jamais vues et les pièces (au plus 100 cases) de forme jamais vue. Le décor n'est pas signalé : sa forme change à chaque niveau.
- *H4* (`FREUD_SURPRISE`) : si le modèle tient une fonction `predict`, le code la vérifie gratuitement après chaque appel sur ses 6 dernières actions du niveau, et lui montre les écarts. La consigne en fait son modèle du monde.
- *Tests* : `analyse/test_nouveau_surprise.py` 8/8 (surprise d'un `predict` identité, aucune pour un `predict` mémoire, nouveautés au niveau 2 de ls20 et seulement là) ; non-régression avec les options coupées.
- *Montage* : v60 = v59 + H3 + H4, mêmes jeux et même durée ; code `freud-arc-code-h3`. Comparé à v59 ; le journal garde la vérification de `predict` à chaque appel.
- *Processus* :
  - un `predict` est tenu (vérifié au moins une fois par le code) dans au moins la moitié des jeux ;
  - la médiane des appels par niveau franchi de rang 2 et plus est inférieure à celle de v59.
- *Résultat* : pas plus de 15 % de niveaux en moins que v59.
- *Décision* : si les deux critères de processus et le résultat tiennent, H3 + H4 entrent dans la candidate. Si aucun `predict` n'est tenu, H4 est réfuté quel que soit le score.

**Banc B, résultat (Colab, 15/10) : « forçage inopérant », on ne conclut rien, selon la règle de validité écrite avant.**
- *Chiffres* : `predict` écrite dans **9 jeux sur 25** (il en fallait 18) ; 4 jeux synthétisés sur 22 (ar25, ls20, sp80, tn36) ; moyenne des retenues 23 % (A : 13 %, plancher 10 %).
- *Pourquoi* : le rappel est arrivé dans les 25 sessions, puisqu'aucune n'avait écrit `predict` en 3 appels. Le modèle s'est alors mis à réfléchir plus longtemps (1 956 jetons de sortie par appel). **11 sessions sur 25 se sont arrêtées sur une réponse coupée à 8 192 jetons**, sans appel d'outil, que le protocole comptait comme une conclusion. C'est un second défaut de protocole, après le budget non dit de A.
- *Quand `predict` est écrite*, elle vaut quelque chose : 4 jeux sur 9 au moins à 18/20, 7 sur 9 au moins à 12/20 (tu93 17, m0r0 13, wa30 12).
- *Décision (mon analyse)* : le levier 5 n'est **pas poursuivi** pour ce concours. Ce n'est pas une réfutation : un banc C (sortie 16 384, réponse coupée relancée sans réflexion) mesurerait enfin la capacité. Mais il faudrait ensuite construire la boucle vérifiée en moins de deux semaines, alors que l'oracle (modèle parfait) ne franchit que 17 niveaux contre 45. H1, où le modèle garde son monde dans ses propres fonctions, en est la forme légère, et elle est déjà en essai.
- *Chargement depuis le Drive* : environ 1 500 s.

**H1, l'étape sans état (v4.28, `FREUD_SANS_ETAT`, avec `FREUD_FONCTIONS`), protocole écrit avant l'essai (15/10).**
- *Montage* : le bras **v59** = les réglages de v58b + H1, sur les 25 jeux, 50 min, passerelle à 8 min. Il est comparé à v58b (49 niveaux, 15,35, 56 % d'appels sans action, médiane 15 appels par niveau franchi).
- *Infrastructure* : aucune fermeture pour inactivité, aucune trace d'erreur Python.
- *Processus (le cœur de l'hypothèse)* :
  - la part d'appels sans action baisse d'au moins 15 points (au plus 41 %) ;
  - la médiane des appels par niveau franchi descend à 12 ou moins.
- *Résultat* : pas plus de 15 % de niveaux en moins que v58b (au moins 42). Le score de la feuille est rapporté.
- *Décision* : si les deux critères de processus et le résultat tiennent, H1 devient la candidate d'une soumission. Si le processus ne bouge pas, l'hypothèse est réfutée quel que soit le score.

**Insister sur un niveau rapporte-t-il encore après 40 appels ? (14/10, `analyse/survie_niveaux.py`, 190 parties des vagues v52 à v56, 493 niveaux tentés.)** Chaque niveau tenté est une observation : les appels passés dessus, et s'il a été franchi ou non (partie arrêtée avant : observation censurée). Un niveau franchi l'est en 19 appels en médiane, 41 au 90e centile, 96 au plus. La chance de le franchir dans les 20 appels suivants **reste à peu près plate jusqu'à 40-60 appels** : niveaux 1 et plus, 35 % au départ, 34 % après 20 appels, 30 % après 40, puis 12,5 % après 60 (16 observations seulement). Niveau 0, dans les vagues où les jeux bloqués restaient servis : 41 %, 62 % après 20, puis 17 % après 40 (12 observations). Deux limites. (1) Au-delà de 40 appels, les échantillons comptent quelques dizaines d'observations. (2) gain40 coupe les jeux bloqués au niveau 0 à 42 appels pile (cn04, g50t, sk48, tn36 en v55), donc les vagues récentes ne disent rien de leur suite. Lecture : un appel vaut à peu près autant, soit 1,5 à 2 % de chance de franchir, sur un jeu qui commence un niveau ou sur un jeu qui y est depuis 40 appels. En soumission, chaque jeu dispose d'environ 200 appels en moyenne (110 jeux, 20 places, ~8 h), donc gain40 ne coupe presque personne. Pas de changement pour la soumission ; piste pour plus tard, une garantie **par niveau** (~60 appels) plutôt que par jeu.

**Sonde automatique à T=0 (Gemini Argon) : écartée, données à l'appui.** Nos parties ne passent que 3 appels en médiane avant leur premier geste (moyenne 3,4 en v55, 3,2 en v56 ; ~30 s par jeu, ~1 % du temps d'un jeu). Une sonde automatique ne pourrait gagner que ces 30 s, et elle coûterait de vraies actions, comptées au score du niveau 1.

**Test de charge à 110 jeux (14/10, 12 h 43 → 13 h 15, machine CPU Kaggle, sans quota GPU ; `kaggle/charge_110`) : tout passe.** Aucune répétition n'avait fait jouer 110 jeux à la fois avec l'ordonnanceur et la veille. Le montage :
- 25 jeux publics + 85 copies renommées ;
- la passerelle fidèle réglée **plus sévère que Kaggle** (fermeture après 8 min sans action) ;
- un faux modèle prêt après 600 s ;
- le cadre officiel **sans `--game`** (il joue tout ce que la passerelle propose) ;
- **le code exact de la soumission** (82dd904) et ses réglages recopiés du notebook version 4 ;
- seuls changent les raisonneurs (paille à 3 s par appel ; les ls20 rejouent leur partie gagnante) et l'échéance (20 min de jeu).

Le résultat :
- La passerelle propose 110 jeux, et le cadre les joue tous.
- 3 gestes de veille pendant l'attente ; **aucune fermeture pour inactivité**. Une seule feuille, fermée par le cadre à 1 806 s (600 + 1 200 + 6).
- 110/110 jeux servis : 42 appels au moins, 66 en médiane, 184 au plus, 7 855 en tout.
- Les 4 copies de ls20 enregistrent leur niveau 1.
- 0 erreur au journal, code retour 0.
- Pic de RAM 3,7 Go sur 31 : les 110 REPL ne démarrent qu'une fois le modèle prêt (5 processus pendant l'attente, 115 ensuite).

Avec le test local à deux bras, la chaîne de la soumission version 4 est validée de bout en bout, sauf le vrai modèle, que v55 (comportement) et v56 (préchauffe, serveur) ont validé à part.

## Relecture « Intelligence fluide : état de l'art et plan pour ARC-AGI-3 » (Sonnet, 14/10, 28 pages) — traitée point par point

Le document (`Intelligence fluide état de l'art et plan pour ARC-AGI-3.pdf`, à la racine) fait trois choses :
- une revue de l'état de l'art : concours ARC 2024-2025, mondes exécutables vérifiés (Tycho, Kepler, Twin, Rodionov), solutions ouvertes (Duck, Franzen) ;
- une lecture critique de notre système et un tri de l'apport de Gemini Argon ;
- une architecture cible (« le modèle propose, le CPU vérifie ») et un plan en dix leviers sur 19 jours.

Thèse centrale : avec des modèles fermés, l'agent qui écrit le jeu en programme, le vérifie par rejeu exact de l'historique et planifie dedans atteint 93 à 100 % des jeux publics. Avec un modèle ouvert, ce n'est pas démontré : AWS mesure 6,8 à 8,4 % pour Qwen3.8-27B, et un modèle du monde écrit en texte a nui chez Franzen. D'où un pari ordonné : étalonner, combler les écarts de perception, puis tester **hors ligne** (oracle, banc de synthèse) avant de construire la boucle vérifiée.

**Ce que le document affirme, confronté au code et à nos mesures (vérifié le 14/10) :**

| affirmation | verdict | preuve |
|---|---|---|
| « un niveau s'arrête à 5 fois la médiane humaine d'actions » | **absent du code** | ni `arc_agi` 0.9.9 (score, feuille) ni `arcengine` ne font référence aux actions humaines hors du calcul du score ; à rechercher dans le rapport technique |
| UNDO compte comme une action ? | **oui** | `update_scorecard` : `take_action` pour les identifiants 1 à 7 |
| RESET compte ? | **oui, +1 action** | `inc_reset_count` : `resets += 1` et `actions += 1`, même pour un RESET non exécuté avant toute action du niveau (mode compétition). D'où la correction sur la veille |
| « vous jouez les niveaux franchis à 0,57 fois l'humain » | **faux pour nous** | actions/humain : médiane 0,70 (v55) et 0,83 (v56), moyenne 0,84 ; 32 à 41 % des niveaux franchis dépassent le plafond de 0,93 et y perdent du score (ft09 n3 : 60 actions pour 23 humaines). Les actions d'expérience ne sont pas « presque gratuites » |
| les soumissions décomptent-elles notre quota GPU ? | **non** | la relance de 7 h et plus de la soumission n° 3 n'a rien pris : 1,19 h restantes à 02 h 20 ; v56 a consommé ~1,06 h ; il reste 0,13 h |
| risque « lecture du code des jeux par le modèle » (Kepler) | **confirmé chez nous** | audit : tn36 (v52b) et sb26 (v53b) ont lu leur propre code puis franchi 2 niveaux chacun ; v55, v56 et Franzen propres. Corrigé par le bac à sable v4.26 ; `analyse/audit_fouille.py` à lancer après chaque vague |
| risque « ~25 % par tranche de 15 appels, constant jusqu'à 60 » | **cohérent** | notre analyse de survie : 30 à 45 % par tranche de 20 appels jusqu'à 40-60 |
| risque « ordonnanceur à 110 files, pannes sur 9 h » | **traité** | test de charge à 110 jeux sur CPU Kaggle : tout passe |

**Les dix leviers, statut au 14/10 au soir :**
1. **Étalonner.**
   - *Fait sur le banc* : Franzen 54 niveaux contre 45 pour nous (×1,2 ; signe 10-6, p = 0,45), les deux propres à l'audit. Selon la règle de décision du document (« proche du vôtre : votre rapport de 0,3 n'est pas celui du benchmark »), la v5 pourrait approcher les solutions publiques au classement.
   - *Classement* : le troisième point manque, puisque la soumission n° 3 a fait 0,00 pour une raison d'infrastructure, corrigée depuis. **S1** = soumission version 4, quand l'utilisateur aura donné le go ; **S2** = la même à l'identique, pour mesurer le bruit du classement. Adopté.
2. **Écarts de perception avec le fork public.**
   - Ce qui nous manque : image ×10 (nous : ×4, un jeton visuel couvre 8×8 cases), image de différence (coupée chez nous), image de la dernière position avant la mort (absente).
   - Ce qui est déjà en place : les animations, en texte (+67 % de niveaux).
   - Écarts mineurs : température 0,6 contre 0,7 ; contexte 64 Ki contre 128 Ki (98 Ki testé en v53).
   - → série v58 après v57, sur les jeux concernés.
3. **Expérience d'oracle.** Faite autrement que proposé : le **vrai moteur** sert de modèle parfait, avec ses actions valides et le franchissement du niveau comme test de but, et une recherche en largeur sur CPU (`analyse/oracle_bfs.py`). Premiers résultats : les premiers niveaux tombent en secondes, souvent bien sous l'humain (ft09 n1 en 4 actions contre 43). La carte complète des 25 jeux est en cours.
4. **Banc de synthèse de règles sur journaux** : à préparer (jeux de transitions enregistrés) ; GPU à partir de samedi.
5. **Vérificateur et planificateur déclenchés par le code** : conditionnés à 3 et 4 (porte de sortie fin de phase B).
6. **Dossier de niveau rejoué.** Notre v4.22 (manuel en texte, époque neuve) n'a rien donné en v56, comme les résumés chez Franzen. La version du document passe des règles **rejouées** en code ; elle vient après le levier 4.
7. **Sonde, Auto-Goto, coupe-circuits.** Sonde écartée : 3 appels médians avant le premier geste. Coupe-circuits déjà en place : sortie plafonnée à 16 384 jetons, délai du REPL.
8. **Ordonnanceur sans coupe précoce** : conforme à notre analyse de survie ; un signal de nouveauté d'états, plus tard.
9. **Banc de charge** : fait (110 jeux).
10. **Gel le mercredi 28/10, trois passes complètes de la candidate figée, code publié** : adopté.

**À écarter, d'accord avec le document** : l'élagage de la réflexion passée (déjà refusé), une taxonomie fermée d'archétypes, une bibliothèque inter-jeux (v4.14 reste coupée), l'adaptation des poids en ligne.

**Règle de mesure, adoptée.** Un essai complet franchit ~24 à 45 niveaux, avec un bruit de Poisson de ±15 à 20 % : il ne voit que des effets d'au moins 50 %. Les composants se jugent sur des mesures plus nombreuses : part d'appels sans action, appels par niveau, transitions rejouées. Le protocole v57 est déjà construit ainsi.

**Pour l'article (8/11).** Déclarer les a priori codés à la main :
- les conventions de jeux ;
- les relations de forme, nées de parties jouées à la main (ls20, g50t, tn36, sp80) ;
- les garde-fous.

Valider chaque aide sur les jeux de contrôle, jamais utilisés pour la concevoir. Rapporter aussi les résultats négatifs : manuel en texte, fonctions conservées, sonde, et la contamination du banc avec sa correction.

**Calendrier adapté** (le quota revient samedi 17/10 à 00:00 UTC) :

| phase | dates | contenu |
|---|---|---|
| A | 14-16/10, sans GPU | S1 dès le go ; oracle ; bac à sable ; banc de synthèse préparé ; écarts de perception codés |
| B | 17-23/10 | v57 (un appel + interface tolérante) ; v58 (perception) ; banc de synthèse sur GPU ; porte de sortie le 23 |
| C | 24-28/10 | intégration, A/B ; gel le mercredi 28 |
| D | 29/10-2/11 | trois passes complètes de la candidate figée ; deux soumissions finales ; code publié |

**Le modèle n'utilise pas nos outils de modèle du monde quand ils sont à sa disposition (confirmé le 14/10).** En v55 et v56 (~4 000 appels), `check(` est appelé 2 et 1 fois, `plan(` 0 et 2 fois, `def predict` 3 et 3 fois, `goto(` 7 et 8 fois. Le document a raison : si la vérification et la planification doivent servir, il faut que le code les déclenche.

**Levier 4 — protocole du banc de synthèse de règles, écrit avant l'essai (14/10).**
- *Données* : générées par le vrai moteur (`freud_arc/banc_synthese.py`, graines fixes), niveau 1 des 25 jeux publics. 60 transitions par jeu (actions valides au hasard, remise à zéro à chaque GAME OVER), dont 20 **retenues**, tirées une fois et jamais montrées au modèle.
- *Session* : un REPL sans jeu et sous bac à sable, chargé des 40 transitions d'historique (`H`). Le modèle écrit `predict(grille, action, ligne, colonne)` et le vérifie avec `check(predict)`, en 8 appels au plus.
- *Juge* : le REPL est rechargé avec les retenues, et `check(predict)` y compte les transitions exactes, jauge masquée.
- *Planchers mesurés à blanc* :
  - l'identité rejoue 92/500 retenues (18 %), et la mémoire exacte n'y gagne rien ;
  - lf52 (17/20), su15 (18/20) et tu93 (11/20) sont trop faciles pour juger une synthèse et sont exclus ;
  - il reste **22 jeux évaluables**.
- *Règle de décision* : un jeu est **synthétisé** si `predict` rejoue au moins 18 des 20 retenues.
  - **feu vert** à la boucle vérifiée (levier 5) avec au moins 7 jeux sur 22 ;
  - **abandon** avec 3 ou moins (repli sur les leviers 2, 6, 7 et 8) ;
  - entre les deux, boucle **ciblée** : elle n'agit jamais sur un modèle non vérifié.
- *Coût estimé* : ~0,6 h de GPU. Notebook prêt : `kaggle/banc_synthese` (code des essais).

**Banc A, résultat (Colab G4, 14/10) : 3 jeux sur 22, donc ABANDON selon la règle. Mais le test a surtout mesuré un défaut du protocole.**
- *Déroulé* : 25 jeux, 200 appels, aucun échec ; 228 s avec 12 sessions en parallèle.
- *Synthétisés* : ar25 20/20, ls20 19/20, tn36 20/20. Moyenne des retenues 13 %, plancher identité 10 %.
- *Mode d'échec* : `def predict` n'est **jamais écrit dans 21 jeux sur 25**. Les 8 appels passent à explorer `H`, et 24 sessions sur 25 finissent sur un appel d'outil, encore en exploration.
- *Quand predict est écrit* (4 jeux) : 3 sont exacts, et tu93 fait 11/20, autant que l'identité. Ces 4 jeux sont sans doute les plus faciles : ce 3 sur 4 ne s'extrapole pas.
- *Réflexion* : médiane de 325 jetons par réponse (max 5 751) ; 20 % des réponses en ont au plus 20.
- *Lecture* : laissé libre, le modèle n'arrive pas à la synthèse en 8 appels. La consigne disait « en quelques appels » sans donner le budget. Ce résultat ne mesure donc pas sa capacité à synthétiser quand on le lui demande. Fichiers : `resultats_colab/banc_1/`.

**Banc B, protocole écrit avant l'essai (14/10, après A et avant tout calcul de B).**
- *Inchangé* : mêmes données, mêmes 25 jeux, même juge, même budget de 8 appels, mêmes réglages du modèle.
- *Deux changements seulement* :
  - la consigne donne le budget : « at most 8 calls in total: write a first predict by your third call at the latest » ;
  - avant le 4e appel, si aucun `def predict` n'a encore été écrit, un rappel : « 5 calls left and no predict yet: write predict now ».
- *Validité* : predict écrit dans au moins 18 jeux sur 25, sinon « forçage inopérant » et rien n'est conclu. Il faut aussi au moins un appel réussi dans la moitié des jeux évaluables.
- *Règle de décision* : celle de A, au mot près : feu vert à partir de 7 sur 22, abandon à 3 ou moins, boucle ciblée entre les deux.
- *Exécution* : après les quatre bras, dans la même session Colab (~5 min de GPU). Cellule « 8. BANC B » de `kaggle/colab/genere.py`.

**Évaluation des leviers sans GPU (14/10, après le go de l'utilisateur pour la soumission S1).**
- **Efficacité (correction du document) : la profondeur reste le levier.** Jouer chaque niveau franchi au plafond n'ajouterait que +0,72 pt (v55 : 11,23 → 11,96 %, recalculé depuis les journaux) et +0,81 pt (v56). Pourtant un tiers de nos niveaux franchis dépassent ce plafond. Le score d'un jeu est plafonné à la part pondérée des niveaux franchis : le gain d'efficacité est borné. Le « 0,57 » du document était faux ; sa conclusion est juste.
- **Levier 8, ordonnanceur : aucun gain, on garde gain40.**
  - *Montage* : simulateur mis à jour (`analyse/simule_ordonnanceur.py`), avec les aptitudes mesurées sur les 50 parties de v55 et v56, 20 places, étapes de 10 appels, 110 jeux, 8,1 h, 200 tirages.
  - *Difficulté ×1* : gain40 52,9 % ± 0,25 ; gain60 52,8 ; garantie par niveau (40 ou 60) 52,6 à 52,8 ; tourniquet 37,1.
  - *Difficulté ×0,5* : gain40 29,6 ± 0,2 ; les variantes 29,2 à 29,4 ; tourniquet 14,4.
  - *Difficulté ×0,25* : gain40 15,9 ± 0,15 ; les variantes 15,4 à 15,7 ; tourniquet 5,2. gain40 est le meilleur ou à égalité aux trois difficultés.
  - La garantie **par niveau**, suggérée par l'analyse de survie, ne fait pas mieux que gain40.
- **Ce que la simulation dit du score à attendre** (mon analyse, avec ses limites).
  - Calée sur notre banc (~85 appels par jeu, ~1,8 niveau par jeu, ~12 %), elle projette ~4,1 niveaux par jeu et ~53 % avec les ~215 appels par jeu de la soumission, si les jeux cachés ressemblent aux publics. S'ils sont deux fois plus durs par appel : ~30 % ; quatre fois : ~16 %.
  - La pondération rend le score convexe en profondeur : le niveau l pèse l.
  - *Limites* : la chance par appel est supposée constante d'un niveau à l'autre ; l'efficacité est supposée humaine ; et la difficulté relative des jeux cachés est inconnue.
  - La solution publique (même modèle, même moteur, ~46 min par jeu en soumission, soit environ notre temps de banc) fait 27,9 au classement pour 15,9 % sur notre banc.
  - **Fourchette honnête pour S1 : 4 à 30, centre ~15-25.** Seule la note de S1 tranchera.
- **Levier 3, oracle (vrai moteur, BFS sur CPU, 2 500 états et 4 min par niveau)**, premier passage :
  - *Ce qu'il franchit* : 12 niveaux 1 sur 25 et 3 niveaux 2, soit **15 niveaux**, contre **45 pour notre agent** (v55) et 54 pour la solution publique. Une recherche aveugle avec un modèle parfait et le but connu fait **trois fois moins bien** que le modèle de langage. Le goulot n'est donc pas seulement la synthèse du modèle : il faut **guider la recherche** (sous-buts, heuristiques), et c'est ce que le modèle apporte.
  - *Complémentarité* : l'oracle franchit le niveau 1 de sk48 (14 actions, humain 61) et de tn36 (7, humain 32), où notre agent échouait en v55. Notre agent franchit le niveau 1 de 11 jeux où l'oracle échoue.
  - *Solutions plus courtes que l'humain* : ft09 4 contre 43, sp80 4 contre 39, cd82 8 contre 55.
  - *Leçon pour le levier 5* : le planificateur CPU ne peut viser que des **sous-problèmes courts** dans un modèle vérifié, sur des sous-buts donnés par le modèle, pas des niveaux entiers. Et l'identité d'un état doit inclure l'état caché. sc25 change un drapeau interne à chaque action sans rien changer à l'écran. Masquer des lignes entières du bord cachait les panneaux et confondait des états (ls20 n2, tu93 n3).
  - *Corrigé* : plateau de départ vrai, masque limité à la barre, signature d'état interne. tu93 passe de 2 à 4 niveaux (n3 en 19 actions, humain 34 ; n4 en 17, humain 42).
  - **Second passage complet (corrigé) : 17 niveaux** : 12 niveaux 1 (les mêmes jeux), 3 niveaux 2 (cd82, tu93, vc33), tu93 jusqu'au niveau 4.
    - Plus aucun cas « épuisé » : chaque échec vient du budget.
    - Comparaison inchangée : **17 contre 45 pour notre agent (v55)** et 54 pour la solution publique.
    - L'oracle bat notre agent sur sk48 (n1), tn36 (n1) et tu93 (4 niveaux contre 2) ; notre agent franchit le niveau 1 de 11 des 13 jeux où l'oracle échoue au niveau 1.
    - Les solutions trouvées sont souvent bien plus courtes que l'humain : cd82 n1 6 contre 55, sk48 14 contre 61, tu93 n4 17 contre 42. Le plafond d'efficacité de 1,15 est donc à portée dès qu'un niveau est compris.
    - Résultats : `resultats/oracle_bfs_14oct_v2.json`.

**Relecture Gemini Argon (14/10) : chaque affirmation chiffrable confrontée à nos mesures avant d'agir.**

| proposition | verdict | ce qui tranche |
|---|---|---|
| préchauffe parallèle des poids (« 20-30 s depuis un NVMe ») | **retenue, chiffre faux** | le disque Kaggle est réseau ; la solution publique lit 185 Go en 237 s (~780 Mo/s, 3 fils) et son serveur est prêt à 537 s, contre 857-1 417 s chez nous ; nos 16 fils de lecteur avaient *ralenti* le chargement (v4.22) |
| époque neuve à chaque niveau + manuel du jeu | **retenue** | même proposition chez Sonnet (G) et Kimi ; combinée aux fonctions conservées (v4.21, mesure Franzen : 7 appels par niveau contre 20) |
| fonctions persistantes (`skills.py`) | **déjà faite** | v4.21, 12 vérifications vertes |
| isomorphismes D4 × échelle | **déjà faite** | relations de forme, v4.15 |
| plafond de sortie à 1 800 jetons | **refusée** | les appels de 1 000 à 4 000 jetons réussissent encore à 10,7 % ; on retient 8 192 (succès 3,4 % au-delà de 8 000) |
| délai de 3 s sur le REPL | **refusée** | la solution publique laisse 30 s ; un BFS écrit par le modèle en a besoin |
| élagage de la réflexion au milieu du préfixe tous les 8 appels | **refusée** | invalide le cache de préfixe ; l'époque par niveau raccourcit le contexte proprement |
| sonde automatique à T=0, synthèse de règles sur CPU, ordonnanceur en 3 phases, banc de 100 jeux mutés | **reportées** | à mesurer avec le quota de samedi ; le banc muté est l'idée la plus utile pour tester l'échelle 110 jeux |

**v56 lancé (14/10, 7 h 54)** : v55 + fonctions conservées + manuel et époque neuve par niveau + plafond 8 192 + préchauffe + garde-fou v4.20 (actif par défaut dans le code publié). Mêmes 25 jeux, chaîne officielle, **45 min** au lieu de 50 (quota : 1,19 h). Critère écrit d'avance : adopté pour la soumission du 15/10 s'il franchit plus de niveaux que v55 sur une majorité des jeux qui diffèrent, sans panne.

**La solution publique de Franzen, rejouée sur notre banc (14/10, accord de l'utilisateur ; on mesure, on ne copie pas).** Leur notebook tel quel, seule leur cellule de personnalisation changée : 25 jeux, 1 passage, ~50 min, même machine. `kaggle/mesure_publique/`.

| | Franzen | nous (v55) |
|---|---|---|
| niveaux franchis | **54** (29,5 % des 183) | 45 (24,6 %) |
| score | **15,88 %** | 12,33 % |
| jetons générés | **1,79 M** | 2,90 M |
| niveaux par million de jetons | **30** | 15,5 |
| flux de requêtes par jeu | 0,4 (10 flux / 25 jeux) | 0,8 (20 places / 25 jeux) |
| appels du modèle par niveau franchi (médiane) | **7** (niv. 1), 6 (niv. 2), 5-6 (niv. 3-4) | 18,5 ; 28,5 ; 18 ; 10,5 |

- **L'hypothèse « leur harnais est dix fois meilleur » est réfutée**, et « notre banc est trompeur » aussi : ils font 16 % ici. L'écart de niveaux n'est pas significatif (10 jeux pour eux, 6 pour nous, test du signe p = 0,45) ; il est de plus *sous-estimé*, car ils avaient deux fois moins de calcul par jeu que nous.
- **Mais ils sont deux fois plus efficaces par jeton, et ils franchissent un niveau en trois fois moins d'appels.** C'est la vraie différence, et elle explique l'écart d'efficacité : il ne s'agit ni de la perception (leurs aides sont presque les nôtres : empreinte d'objet indépendante de la rotation, `board_changed` contre `gameplay_changed`, animations image par image), ni du moteur.
- **Le mécanisme visible dans sb26** (6 niveaux contre 1 pour nous) : le modèle trouve la procédure au niveau 3, puis les niveaux 4, 5, 6 et 7 tombent en **~15 actions et 2 appels chacun**. Leur harnais écrit à chaque tour : *« Vos fonctions conservées des appels précédents : state(), measure_k(), click(p), move(color, target). Leur présence ne prouve pas qu'elles soient justes ; révisez-les si de nouvelles preuves les contredisent. »* Au niveau 4, le modèle n'écrit rien de neuf : « All 7 placed. Now SPACE. » Notre REPL garde bien les fonctions, mais **après une compaction, le modèle ne sait plus qu'il les a écrites** — notre résumé dit seulement « vos variables sont intactes ».
- **Il joue aussi par programmes plus longs** : une boucle de contrôle ou un solveur dans un seul appel, là où nous alternons un geste et une lecture.

**Où partent nos jetons (v55, 2,90 M).** 164 appels de plus de 4 000 jetons (7,7 % des appels) en consomment **37 %**. Avec une fenêtre de 6 appels derrière chaque appel : succès à 14,1 % après un appel court, 11,3 % après un appel de 4 000 jetons ou plus, **3,4 % (2 sur 58) après 8 000 jetons ou plus** — réflexions qui s'emballent vers la limite de 16 384. Un plafond vers 8 000 rendrait ~14 % des jetons, un gain modeste. Un niveau nous coûte en médiane 21 000 jetons de sortie.

**Prévision enregistrée AVANT le score de la soumission 57160608** (pour ne pas la reconstruire après coup). Le rapport classement/local de 0,3 venait de v4.6, un système bien plus faible. Franzen donne 15,9 % ici pour 27,6 à 31,5 au classement, soit un rapport de ~1,9 pour ~2,2 fois plus de calcul par jeu en soumission. Notre v55 fait 12,3 % ici, avec ~1,9 fois plus de calcul par jeu en soumission. Si notre harnais se généralise comme le leur : **18 à 25**. Comme v4.6 : **4 à 5**. Intervalle honnête : 4 à 25. Résultat attendu vers 11 h 30 locale.

**Soumission n° 3 envoyée : 57160608, le 14/10 à 00 h 11 UTC (2 h 11 locale).** Version 3 du notebook `cakpovital/freud-arc-soumission` : la configuration validée par v55 (20 places, fenêtre 64 000 en jetons réels, GDN none, gain40, animations, relations de forme, effets à distance ; carnet de théorie désactivé). Le créneau du jour s'ouvre bien à minuit UTC.

Deux incidents de procédure, sans conséquence mais à retenir :
- **La tâche planifiée est morte sans bruit** (code 0xC000013A, après sa première ligne de journal, historique des tâches désactivé : cause inconnue). Les tâches de fond de Claude et le Planificateur ont chacun déjà lâché une fois : pour un envoi qui compte, **le script doit se vérifier lui-même contre la liste des soumissions**.
- **Le CLI Kaggle n'écrit pas « Successfully submitted » en compétition de code** : il écrit « 0 submissions remaining today. », la quantité qui *reste* après l'envoi. Je l'ai lu comme un refus. Ce qui fait foi : `kaggle competitions submissions`.

**Relectures n° 5 : le gain le plus rentable était une vérification, pas une fonctionnalité (14/10).** Quatre relectures (Gemini, Kimi, GPT, Sonnet) convergent : *« le modèle ne manque pas d'actions, il manque d'hypothèses »* ; *« c'est un problème de harnais, pas de modèle »*. Mais le point le plus utile était celui-ci (Sonnet, 8.5) : **« rejouez vos solutions à la main à travers le harnais ; aucune action ne doit être refusée. »** Écrit : `analyse/non_regression_mains.py`, 0 h de GPU.

**Résultat : 11 des 29 actions de la partie GAGNANTE de g50t étaient refusées par nos propres garde-fous.**

- **La cause est de fond.** La prémisse du garde — « même plateau visible + même action = même résultat, le jeu est déterministe » — est **fausse dès qu'un jeu a un état caché**. g50t est une boucle temporelle : appuyer contre un mur n'a aucun effet visible, mais **enregistre la trajectoire du fantôme** qui rejouera. Le garde rendait notre propre stratégie gagnante impossible.
- **Un second défaut, trouvé en corrigeant le premier.** `interface()` exige deux actions distinctes pour tenir une ligne pour une jauge (garde v4.1, contre un faux positif réel). Conséquence : **un modèle qui répète un seul geste n'obtient jamais le masquage de la minuterie**, chaque action « change » donc le plateau, et ni le garde-fou ni le détecteur de stagnation ne peuvent s'armer — exactement dans le cas où ils servent.
- **Correctifs (v4.20).** Deux observations sans effet avant tout refus ; un seul refus par (état, geste), avec un message qui promet que le prochain essai sera joué — et le test vérifie la promesse ; extinction des gardes au-delà de 8 refus sur un niveau ; signal d'état « utile » indépendant d'`interface()` pour la stagnation. Les trois parties à la main passent intactes (0 refus). Le garde protège encore, moins fort : 1 refus sur 8 clics morts, contre ~5 avant.
- **L'arbitrage est clair** : une action inutile coûte une fraction du crédit d'un niveau ; une découverte manquée coûte le niveau entier *et tous ceux du dessus*. Les quatre relecteurs avaient prévenu (Kimi : « piège du paternalisme de harnais »).
- **Le test devient permanent.** Toute modification des garde-fous doit le repasser.

**Le carnet de théorie (v4.19), l'item n° 1 unanime.** `freud_arc/repl/theorie.py` : hypothèses avec leur test et leur statut, règles, inconnues, famille de jeu — tenus **par le code**, dans le REPL, donc ils **survivent à la compaction** (ce que les notes en prose ne font pas). Le code peut les *mesurer*, d'où le **détecteur de stagnation** : après 12 actions sans changement d'état utile et sans révision, l'action suivante est refusée et une révision est demandée. Borné : 2 révisions par niveau au plus, et le détecteur s'éteint dès que le modèle passe outre avec `force=True` — il vient de nous dire que l'invisible compte ici. Derrière `FREUD_THEORIE`, donc ablatable. Testé en local (le détecteur déclenche, les parties gagnantes passent).

**Correction : « 90 % en local » était une conversion circulaire** (Sonnet, 8.1). Le chiffre venait de 30 ÷ 0,3, avec un rapport mesuré sur deux points — et le rapport de v4.6 vaut en réalité entre 0,19 et 0,74, puisque son local allait de 1,2 à 4,6 %. Avec cette plage, 90 % en local vaudrait entre 17 et 67 au classement. **Le rapport mesure comment NOTRE harnais généralise, pas une table de conversion.** Compas retenu à la place : niveaux par jeu, et le rapport local/caché lui-même.

**Notre formule de score était trop généreuse.** Le code officiel (`arc_agi/scorecard.py`, `to_score`) plafonne le score d'un jeu à la part pondérée des niveaux franchis : le bonus de 1,15 compense un niveau lent, il ne fait pas passer un jeu au-dessus de 100 %. Corrigé dans `freud_arc/banc.py` : v5.0 = **19,42 %** (et non 22,03 %), v5.1 = 7,38 %.

**Le RESET ne remet pas le compteur à zéro.** Vérifié dans `arc_agi/scorecard.py` : les actions d'un niveau sont la différence du compteur cumulé entre deux niveaux franchis, et un RESET ajoute une action. Rejouer un niveau « proprement » après l'avoir compris ne rachète rien (idée d'un relecteur, écartée).

**Où sont les points (sensibilité sur v5.0, formule officielle).**

| scénario | score |
|---|---|
| réel | 19,42 % |
| mêmes niveaux, chacun en autant d'actions que l'humain | 20,25 % |
| un niveau de plus par jeu, à l'efficacité humaine | 28,67 % |
| un niveau de plus par jeu, en deux fois les actions humaines | 23,30 % |
| deux niveaux de plus par jeu | 41,16 % |
| les deux jeux à 0 franchissent leur premier niveau | 19,97 % |

Le levier est la **profondeur**, pas l'efficacité : sur les niveaux franchis, nous jouons déjà en 0,57 fois les actions humaines. Un niveau franchi coûte 10 à 25 appels ; un niveau où le modèle bloque en brûle 50 à 90. L'ordonnanceur devrait donc suivre les appels depuis le dernier niveau franchi, et non « a déjà franchi un niveau ».

**L'ordonnanceur de la soumission, simulé (`analyse/simule_ordonnanceur.py`).** 110 jeux, 12 places, 8,1 h, aptitudes tirées de v5.0. La chance de franchir un niveau est mesurée avec censure (les parties arrêtées par l'échéance) : 24 à 32 % par tranche de 15 appels, à peu près constante jusqu'à 60 appels.

| politique | aptitudes v5.0 | × 0,5 | × 0,25 |
|---|---|---|---|
| tourniquet | 25,1 % | 9,9 % | 3,7 % |
| classes (actuelle) | 36,6 % | 19,5 % | 10,3 % |
| classes + bloqué après 60 appels | 38,4 % | 21,5 % | 10,9 % |
| **gain attendu par appel** | **38,6 %** | **22,0 %** | **12,3 %** |

Les niveaux absolus ne prédisent pas le classement ; seule la comparaison compte. Code v4.13 : politique « gain » (`FREUD_ORDO`) et admission par la place dans le cache KV (`FREUD_KV_BUDGET=auto`, 85 % du cache annoncé par le serveur).

**Deux jeux à zéro, joués à la main (13/10 au soir) avec la même grille que le modèle.**

- **ls20, niveau 1 en 14 actions** (humain 22 ; le modèle : 0, ou 46 à 80). La clé portée, dessinée en bas à gauche et agrandie deux fois, est la serrure (en haut) tournée d'un quart de tour. Une case spéciale fait tourner la clé ; on la porte ensuite jusqu'à la serrure. Le modèle voyait les deux formes, les croyait décoratives, et a pris une croix blanche pour l'avatar.
- **g50t, niveau 1 en 29 actions** (humain 78 ; le modèle : 0 sur 3 essais). C'est une boucle temporelle. SPACE relance le passage, et un fantôme gris rejoue le passage précédent. Un bouton est une plaque de pression : tant qu'on y reste, une porte 30 cases plus bas est ouverte. On fait tenir le bouton par le fantôme pendant qu'on franchit la porte.
- **Ce qui manquait au modèle, en termes généraux** : relier deux formes qui se correspondent à une rotation près, et relier une cause sous l'avatar à un effet lointain. D'où la v4.15 (relations de forme dans `segmentation()`, deux conventions) et la v4.16 (« REMOTE EFFECT » dans le rapport d'une action, plus de 4 cases loin de l'avatar, muet si cela arrive à plus d'un geste sur deux). Les deux sont vérifiées sur ces deux jeux, sans fausse alerte ailleurs, et actives avec `FREUD_RELATIONS=1`.

**Les animations : l'information que le harnais jetait (v4.17).** Deux autres jeux joués à la main.

- **sp80** (le modèle : 1 niveau en 481 à 636 actions, humain 39). SPACE ouvre un robinet. Le liquide coule 22 images durant, puis la dernière image l'efface.
- **tn36, niveau 1 en 7 clics** (humain 32 ; le modèle : 0 ou 2 niveaux). Le bouton exécute un petit programme de 5 interrupteurs : la tige allume l'instruction, la tête choisit bas ou droite. L'objet avance d'un pas par image, puis revient au départ si la cible est manquée.
- **La cause est chez nous.** `grille_de()` ne gardait que la dernière image de chaque action, si bien que le modèle n'a jamais vu ni le liquide ni le programme s'exécuter.
- **Mesure sur les 13 jeux de développement** (40 actions au hasard) : des animations dans ft09 (37 sur 40), sb26 (26), g50t (19), lf52 (13) et sp80 (8). Le rapport d'une action décrit maintenant, par objets, deux moments distincts de l'animation et la trajectoire image par image (« MOVES frame by frame: yellow 4x4: down 4, right 4, down 4, (-8,-4) »). Une animation déjà rapportée pour ce geste et ce niveau n'est plus répétée : l'éclair de ft09 ne sort qu'au premier clic.
- **Bilan des quatre parties à la main** (ls20, g50t, sp80, tn36) : chaque fois, le niveau 1 tombe en moins d'actions que l'humain, avec la même grille que le modèle. Chaque fois aussi, la clé était une information que nos outils ne mettaient pas en avant : une relation de forme, un effet lointain, une animation.

**Apprentissage en ligne entre jeux (v4.14, idée de l'utilisateur).** Quand un jeu franchit un niveau, le modèle écrit une leçon générale dans `notes['lesson']`. Elle est proposée aux autres jeux de la session comme hypothèse, au début d'un jeu ou d'un niveau (`FREUD_BIBLIOTHEQUE=1`). On n'échange jamais les leçons entre deux passages d'un même jeu. Température réglable (`FREUD_TEMPERATURE`, 0,6 par défaut).

**Plan de la nuit du 13 au 14/10.** v52a et v52b (comptage réel, avec ou sans le réglage GDN), puis la vague 2 : 26 parties, 20 places et fenêtre de 64 000 contre 12 places et 98 000, toutes deux avec l'ordonnanceur « gain ». Ensuite la vague 3 (relations et effets à distance ; bibliothèque) et la soumission à 02 h avec la meilleure configuration validée.

**Les quatre essais à configuration voisine** (v4.2b, v4.3a, v4.6a, v4.6b) font 7, 7, 10, 7 niveaux et 1,89, 2,08, 4,58, 1,17 %. L'écart d'un essai à l'autre (environ ±1,5 point) dépasse tout ce que nos changements ont produit jusqu'ici. Dorénavant, deux passages par jeu (`repetitions=2`) pour chaque décision.

**Règle fixée avant les essais v4.6a (`goto`) et v4.6b (plafond 3 000, priorité), pour la soumission du 13/10.** La base est la configuration v4.3 + MTP. Un ajout entre s'il ne fait pas de dégât : pas plus de 2 niveaux perdus sur 13 jeux, aucune panne, aucun jeu sans appel. Le drapeau de priorité entre si le serveur démarre avec lui. Une seule passe ne peut pas montrer un gain : elle ne peut que révéler une casse.

**Lecture de la v4.1.** Le harnais n'est plus le verrou principal : le modèle raisonne peu (sur ls20, il relit trois fois la même zone en se trompant de coin) et ne modélise jamais le jeu. Prochain levier : un modèle dense de 27 B (celui du harnais de référence), avec un budget en temps et non en appels.

**Leçon des deux essais avec raisonneur.** Un modèle de 30 B, laissé aux commandes, fait pire que l'exploration systématique. Les gains mesurés viennent du code : masquer l'interface (+27 %), raisonner par catégorie d'objet (+70 %). Le raisonneur ne reviendra que dans des rôles étroits et vérifiés, mesurés contre l'explorateur v3.

**Pourquoi la v1 a échoué**, d'après le journal de ses 750 appels :

1. **Réflexions coupées.** 55 % des réponses ont été coupées à 8 192 jetons en pleine réflexion. Dans 195 cas, notre lecteur a pris un *brouillon* de JSON pour une décision.
2. **Un geste par appel.** 30 appels de ~140 s n'ont joué qu'environ 30 des 400 actions ; l'explorateur a fait le reste.
3. **Des règles creuses, faute de matière.** Le modèle répétait la consigne : « le but est un objet qu'il faut cliquer ».
4. **Un contresens sur le coût.** Le modèle croyait qu'une macro ne coûte qu'une action.

**La v2, l'« enquêteur »**, répond point par point :

1. le modèle *Instruct* répond directement ;
2. l'explorateur enquête d'abord ;
3. un registre des effets, tenu par le code, sert de matière ;
4. des plans de 20 pas, avec des appels déclenchés par des événements ;
5. la consigne dit qu'une macro coûte autant d'actions que de pas.

Deux défauts de mesure ont aussi été corrigés : l'avatar est maintenant suivi par objets appariés (et non par couleur), et l'interface est détectée par lignes.

## Post-entraînement : règles écrites avant (25/10)

**La session d'entraînement** (`kaggle/entrainement_lora/`, jeu `cakpovital/freud-arc-donnees-lora`) applique G1 dans la session (seuils plus haut). Deux additions du 25/10 :
- si l'exemple le plus long dépasse 25 s ou 90 Gio, les exemples trop longs sont retirés, puis on remesure ;
- si G1 échoue avec les images, on retente en texte seul.

La LoRA n'est **retenue** que si elle bat le modèle de base sur l'évaluation réservée (NLL, marge `--min_delta`) sans faire monter de plus de 3 % la NLL du texte générique (garde-fou de dérive). Sinon, rien n'est fusionné.

**L'évaluation (E90, à venir)** : un banc à deux bras de front, base et LoRA, mêmes réglages de harnais, 25 jeux, une passe.
- **Préalable** : le test à trois voies (`fusion_push.py verify`) dit « PRIS ». Sinon, la LoRA n'a pas pris dans le serveur et le banc ne mesure rien.
- **Adoption pour les soumissions** si les deux conditions tiennent :
  - (a) niveaux franchis, LoRA ≥ base sur les 25 jeux ;
  - (b) sur les 5 jeux réservés (cd82, ft09, lp85, sp80, vc33 ; jamais vus à l'entraînement), LoRA ≥ base − 1 niveau.
- Le bruit d'un banc (±20 à 50 %) ne permet pas d'établir un petit gain. Le classement tranche, à raison d'une soumission par jour, et une finale garde toujours le modèle de base.

**Élagage des experts et brouillon MTP** : chacun n'entre dans un banc que s'il passe d'abord son contrôle sur GPU.
- Élagage : le serveur charge, le cache KV annoncé augmente, et les logprobs restent proches de celles du modèle non élagué sur des séquences fixes.
- Brouillon MTP : l'acceptation spéculative monte, mesurée par `fusion_push.py spec`.

## La chaîne de soumission

- **Le cadre officiel** (`ARC-AGI-3-Agents`, via le kit `arcprize/ARC-AGI-3-Kaggle-Starter`) joue chaque jeu dans un fil, tous en même temps, sur une feuille de score unique. La passerelle écrit `submission.parquet`.
- **Notre adaptateur** (`kaggle/soumission/my_agent.py`) y branche l'agent. Il ajoute une échéance commune à 8 h 15 : le cadre n'en a aucune, et une feuille jamais fermée ne compte pas. Il construit aussi des coordonnées de clic propres à chaque jeu, parce que `GameAction.set_data` écrit sur un membre d'énumération partagé entre les fils.
- **La répétition locale** (`kaggle/soumission/repetition.py`) rejoue la soumission entière contre le serveur d'`arc_agi` en mode compétition, avant tout envoi. Les soumissions sont limitées à une par jour.

## Plan

| quand | quoi |
|---|---|
| 12/10 | sonde de la machine ✓ ; roues vLLM ; banc LLM |
| 13-15/10 | harnais : client OpenAI-compatible, perception texte, macros, vérification. Plomberie testée localement avec un faux raisonneur, puis sur Kaggle avec le vrai modèle sur les 25 jeux publics |
| 16-25/10 | itérations sur les invites, les macros et le budget, mesurées jeu par jeu |
| tôt | une soumission de sécurité, pour valider le format |
| ≤ 2/11 | soumission finale |
| ≤ 8/11 | article |

## Interface de la compétition

Sources : la documentation et les notebooks publics.

- Une vraie soumission se reconnaît à `KAGGLE_IS_COMPETITION_RERUN` (« 1 » ou « true »).
- Dans ce cas, attendre la passerelle (`ARC_BASE_URL`, par défaut `http://gateway:8001/`, route `api/games`), puis `Arcade(operation_mode=COMPETITION, arc_base_url=..., environments_dir="")` et ses `available_environments`.
- `ONLY_RESET_LEVELS=true` : un RESET rejoue le niveau, pas le jeu.
- Hors soumission, on joue les 25 jeux du dossier `environment_files`, et Kaggle attend tout de même un `submission.parquet` (colonnes `row_id`, `game_id`, `end_of_game`, `score`).
- Faire un premier geste tôt : un notebook inactif trop longtemps peut être arrêté.
