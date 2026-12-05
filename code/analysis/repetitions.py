# Mesure demandee par Qwen : le modele retente-t-il la meme chose ? RESET par niveau, jetons apres le premier echec, repetition des suites d'actions d'un essai a l'autre.
import json, statistics, sys
sys.stdout.reconfigure(encoding="utf-8")
R = "resultats_kaggle/banc_31/"  # depuis la racine du depot


def nom(h):
    a = h["action"]
    d = a.get("data") or {}
    return a["id"] + ("(%s,%s)" % (d.get("x"), d.get("y")) if "x" in d else "")


for bras in ("banc-r448n22ebv", "banc-f5"):
    runs = json.load(open(R + bras + "/benchmark.json", encoding="utf-8"))["game_runs"]
    tot_j, apres_j, n_reset, n_act, essais_niv, rep_ens, rep_prefixe, n_comp = 0, 0, 0, 0, [], 0.0, 0.0, 0
    for g in runs:
        H = g["history"][1:]                       # le premier RESET ouvre la partie
        fins = []
        c = 0
        for a in g["actions_per_level"]:           # comptes par niveau, RESET compris ou non selon le harnais : on segmente par cumul
            c += a
            fins.append(c)
        niveau, i = 0, 0
        essais = [[]]
        jetons_niv = [0, 0]                        # avant / apres le premier RESET sur ce niveau
        for k, h in enumerate(H):
            nm = nom(h)
            t = h.get("generated_tokens") or 0
            tot_j += t
            if nm.startswith("RESET"):
                n_reset += 1
                essais.append([])
            else:
                n_act += 1
                essais[-1].append(nm)
            jetons_niv[1 if len(essais) > 1 else 0] += t
            apres_j += t if len(essais) > 1 else 0
            if niveau < len(fins) and k + 1 >= fins[niveau]:      # fin de niveau
                essais_niv.append(len(essais))
                vus = set()
                for e in essais:
                    if vus and e:
                        rep_ens += sum(x in vus for x in e) / len(e)
                        n_comp += 1
                    vus |= set(e)
                essais = [[]]
                jetons_niv = [0, 0]
                niveau += 1
    print("%s : %d actions, %d RESET (%.1f %% des actions, %.1f par jeu)" % (bras, n_act, n_reset, 100 * n_reset / max(1, n_act), n_reset / len(runs)))
    print("  jetons generes %.2f M ; depenses apres un premier RESET sur le niveau : %.1f %%" % (tot_j / 1e6, 100 * apres_j / max(1, tot_j)))
    print("  essais par niveau : median %d, moyenne %.2f, part des niveaux en 1 essai %.0f %%, en 3+ essais %.0f %%" % (
        statistics.median(essais_niv), statistics.mean(essais_niv), 100 * sum(e == 1 for e in essais_niv) / len(essais_niv), 100 * sum(e >= 3 for e in essais_niv) / len(essais_niv)))
    if n_comp:
        print("  apres un RESET, part des actions deja vues sur ce niveau : %.0f %% (normal : il faut rejouer le debut)" % (100 * rep_ens / n_comp))
