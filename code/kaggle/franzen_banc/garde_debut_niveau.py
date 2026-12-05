# FREUD-ARC E122 : a la vidange, garder le debut du niveau en cours et couper le milieu (livre de leoprovorov, entree 110, jamais
# testee). Bras pin du banc.
#
# Pourquoi : la vidange retire le plus ancien. Au-dela de ~17 echanges sur un niveau, le modele perd l'image de depart et sa
# premiere analyse ; sur les niveaux de 16 a 25 echanges, la chance de franchir tombe de 9,3 % a 3,8 % par echange apres une vidange.
#
# Quoi : si le debut du niveau en cours vient d'etre retire, ses premiers echanges complets reviennent juste apres la consigne,
# dans la limite de _PIN_JETONS. Le niveau se lit dans « Current state: step N, level K », present dans tous les messages user.
#
# Cache : une vidange oblige deja le serveur a relire la conversation. Le bloc garde reste ensuite en tete, donc dans le prefixe
# stable. Toute erreur laisse la vidange inchangee.
import re as _re_pin

import inference.agent.tool_agent as _ta_pin

_PIN_JETONS = 10000
_PIN_ETAT = _re_pin.compile(r"Current state: step \d+, level (\d+)")


def _pin_role(message):
    return str(message.get("role", "")).strip()


def _pin_niveau(message):
    """Le niveau ecrit dans un message user, sinon None."""
    if _pin_role(message) != "user":
        return None
    contenu = message.get("content")
    if isinstance(contenu, list):
        contenu = " ".join(str(p.get("text", "")) for p in contenu if isinstance(p, dict))
    trouve = _PIN_ETAT.findall(contenu) if isinstance(contenu, str) else []
    return int(trouve[-1]) if trouve else None


def _pin_bloc(self, messages, premier_garde):
    """Les premiers echanges complets du niveau en cours, pris dans la partie retiree ; [] s'il n'y a rien a garder."""
    niveaux = [(i, n) for i, n in ((i, _pin_niveau(m)) for i, m in enumerate(messages)) if n is not None]
    if not niveaux:
        return []
    courant = niveaux[-1][1]
    debut = None
    for i, n in reversed(niveaux):
        if n != courant:
            break
        debut = i
    if debut >= premier_garde:
        return []
    vide = self._estimate_request_input_tokens([messages[0]])
    fin = debut
    while fin < premier_garde:
        suite = fin + 1
        while suite < len(messages) and _pin_role(messages[suite]) != "user":
            suite += 1
        if suite > premier_garde:
            break
        if self._estimate_request_input_tokens([messages[0], *messages[debut:suite]]) - vide > _PIN_JETONS:
            break
        fin = suite
    return messages[debut:fin]


_pin_original_trim = _ta_pin.ToolAgent._trim_messages_for_context


def _pin_trim(self, messages, *args, **kwargs):
    result = _pin_original_trim(self, messages, *args, **kwargs)
    try:
        premier_garde = len(messages) - (len(result) - 1)
        if len(result) >= 2 and premier_garde > 1 and messages[premier_garde:] == result[1:]:
            bloc = _pin_bloc(self, messages, premier_garde)
            if bloc:
                print(f"PIN_LEVEL_START kept {len(bloc)} messages of {premier_garde - 1} dropped", flush=True)
                return [result[0], *bloc, *result[1:]]
    except Exception as exc:
        print(f"PIN_LEVEL_START error (drain unchanged): {exc!r}", flush=True)
    return result


_ta_pin.ToolAgent._trim_messages_for_context = _pin_trim
print("PIN_LEVEL_START_PATCH on", flush=True)
