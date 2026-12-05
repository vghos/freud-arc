# -*- coding: utf-8 -*-
"""Cache KV en NVFP4 pour l'attention clairsemee QSA de Qwen3.8-Flash-Next, dans le SGLang de Pennyroyal (29/10/2026).

POURQUOI (E111). Mesure sur nos journaux (meme modele, meme moteur, MTP, KV FP8) : le debit total passe de ~800 jetons/s
a 10 requetes simultanees a ~1 010 a 16 (+26 %) ; c'est la memoire KV qui empeche de monter (a 14 parties de front, le
cache FP8 sature). Le NVFP4 (4 bits + un facteur FP8 par bloc de 16) divise par ~1,8 le cout d'un jeton du cache. xz
(4e, 52,95, les memes poids que nous) s'en sert. Chez nous (E94), le serveur refusait de demarrer : le garde-fou n'accepte
pas QSA, et la lecture de QSA suppose un tampon FP8.

CE QUE FAIT CE CORRECTIF (cinq fichiers, actif seulement si FREUD_KV4_QSA=1 dans l'environnement du serveur) :
  1. server_args.py : le garde-fou KV4 laisse passer QSA.
  2. fp4_kv_cache_quant_method.py : table des echelles globales dimensionnee pour tous les numeros de couche (512) ; pas
     d'espace de travail FP8 plein (QSA dequantifie seulement les jetons qu'il lit).
  3. memory_pool.py : le pool hybride ecrit avec k_scale=1.0 (un flottant Python) ; la quantification en ferait un
     tenseur GPU a chaque ecriture (copie CPU -> GPU, interdite pendant la capture des graphes CUDA) : on prend les
     echelles deja sur le GPU (les memes a la relecture).
  4. pool_configurator.py : la capacite ne compte plus l'espace de travail.
  5. qwen_sparse_attn_backend.py : decodage (et verification MTP) : le noyau de rassemblement existant, generique en
     forme et en type, copie les seules lignes choisies (top-k), une fois sur les octets FP4 (vus en FP8 d'un octet :
     copie bit a bit), une fois sur les facteurs ; le petit paquet est dequantifie en FP8 ; le noyau d'attention (trtllm
     ou FA) recoit exactement ce qu'il recoit avec un cache FP8. Prefill par morceaux : meme chose sur le contexte rassemble.

Application atomique : tous les textes attendus sont verifies AVANT toute ecriture ; un correctif deja applique est
reconnu (idempotent). En cas d'ecart, rien n'est ecrit et l'appelant reste en FP8.

    python kaggle/kv4/correctif_kv4_qsa.py <dossier sglang>          # applique (essai : sur une copie)
"""
import os
import py_compile
import sys

ACTIF = 'os.environ.get("FREUD_KV4_QSA") == "1"'

# --- 1. garde-fou de configuration ----------------------------------------------------------------------------------
C1 = ("srt/server_args.py",
      "                        assert attention_backend in KV4_ATTENTION_MHA_BACKEND_CHOICES, (\n",
      "                        assert attention_backend in KV4_ATTENTION_MHA_BACKEND_CHOICES or __import__(\"os\")"
      ".environ.get(\"FREUD_KV4_QSA\") == \"1\", (  # FREUD-ARC : QSA\n",
      "garde-fou KV4")

# --- 2. methode NVFP4 : echelles pour tous les numeros de couche, pas d'espace de travail plein ----------------------
C2a = ("srt/layers/quantization/fp4_kv_cache_quant_method.py",
       "        self.k_scales_gpu = torch.ones(num_layers, dtype=torch.float32, device=device)\n"
       "        self.v_scales_gpu = torch.ones(num_layers, dtype=torch.float32, device=device)\n"
       "        self.k_scales_float = [1.0] * num_layers\n"
       "        self.v_scales_float = [1.0] * num_layers\n",
       "        # FREUD-ARC : indexees par numero de couche GLOBAL (pool hybride) : une place par couche possible\n"
       "        _n = max(num_layers, 512) if __import__(\"os\").environ.get(\"FREUD_KV4_QSA\") == \"1\" else num_layers\n"
       "        self.k_scales_gpu = torch.ones(_n, dtype=torch.float32, device=device)\n"
       "        self.v_scales_gpu = torch.ones(_n, dtype=torch.float32, device=device)\n"
       "        self.k_scales_float = [1.0] * _n\n"
       "        self.v_scales_float = [1.0] * _n\n",
       "echelles NVFP4")
C2b = ("srt/layers/quantization/fp4_kv_cache_quant_method.py",
       '    name = "nvfp4"\n    SCALE_BLOCK_SIZE = 16\n',
       '    name = "nvfp4"\n    SCALE_BLOCK_SIZE = 16\n\n'
       "    def dequant_workspace_dtype(self):\n"
       "        # FREUD-ARC : QSA dequantifie les seuls jetons qu'il lit, dans ses tampons : pas d'espace de travail plein\n"
       "        if __import__(\"os\").environ.get(\"FREUD_KV4_QSA\") == \"1\":\n"
       "            return None\n"
       "        return super().dequant_workspace_dtype()\n",
       "espace de travail NVFP4")

# --- 3. pool : echelles GPU a l'ecriture (le pool hybride passe 1.0) -------------------------------------------------
C3 = ("srt/mem_cache/memory_pool.py",
      "    def _quantized_scales(self, global_layer_id: int, k_scale, v_scale):\n"
      '        if k_scale is None and hasattr(self.quant_method, "k_scales_gpu"):\n',
      "    def _quantized_scales(self, global_layer_id: int, k_scale, v_scale):\n"
      "        # FREUD-ARC : un flottant deviendrait un tenseur GPU a chaque ecriture (copie interdite en capture CUDA)\n"
      "        if (k_scale is None or (isinstance(k_scale, float) and " + ACTIF + ")) and hasattr(\n"
      '            self.quant_method, "k_scales_gpu"\n'
      "        ):\n",
      "echelles a l'ecriture")

# --- 4. capacite : sans espace de travail -----------------------------------------------------------------------------
C4 = ("srt/model_executor/pool_configurator.py",
      "                # FP4 prefill uses one shared FP8 dequant workspace across layers.\n"
      "                cell_size += n * k * 2 * kv_size\n",
      "                # FP4 prefill uses one shared FP8 dequant workspace across layers.\n"
      "                if __import__(\"os\").environ.get(\"FREUD_KV4_QSA\") != \"1\":  # FREUD-ARC : QSA n'en a pas\n"
      "                    cell_size += n * k * 2 * kv_size\n",
      "capacite")

# --- 5. QSA : lecture du cache NVFP4 ----------------------------------------------------------------------------------
QSA = "srt/layers/attention/qwen_sparse_attn_backend.py"
C5a = (QSA,
       "_TRTLLM_SPARSE_PAGE_SIZE = 64\n",
       "_TRTLLM_SPARSE_PAGE_SIZE = 64\n\n\n"
       "def _freud_kv4_pool(pool) -> bool:\n"
       '    """FREUD-ARC : le pool garde-t-il le K/V en NVFP4 (donnees compactees + facteurs d\'echelle) ?"""\n'
       '    full = getattr(pool, "full_kv_pool", pool)\n'
       '    return bool(getattr(full, "is_quantized_kv_cache", False)) and (\n'
       '        getattr(full, "k_scale_buffer", None) is not None\n'
       "    )\n",
       "detection du pool NVFP4")

C5b = (QSA,
       "    def _forward_paged_attention(\n"
       "        self,\n"
       "        q: torch.Tensor,\n"
       "        layer,\n"
       "        forward_batch,\n"
       "        topk_indices: torch.Tensor,\n"
       "    ) -> torch.Tensor:\n"
       "        pool = self.token_to_kv_pool\n"
       "        k_buffer = pool.get_key_buffer(layer.layer_id)\n",
       '''    def _freud_kv4_dequant(self, pool, layer, k4, ks, v4, vs):
        """FREUD-ARC : FP4 compacte + facteurs -> FP8, avec l'echelle globale du pool (celle de l'ecriture)."""
        full = getattr(pool, "full_kv_pool", pool)
        return full.quant_method.dequantize_prev_kv(k4, ks, v4, vs, layer.layer_id)

    def _freud_kv4_contexte(self, pool, layer, k_buffer, v_buffer, gather_index):
        """FREUD-ARC : contexte rassemble du prefill par morceaux ; en NVFP4, rassemble puis dequantifie en FP8."""
        if k_buffer is not None:
            return k_buffer.index_select(0, gather_index), v_buffer.index_select(0, gather_index)
        k4, v4, ks, vs = pool.get_raw_kv_buffer(layer.layer_id)
        return self._freud_kv4_dequant(
            pool,
            layer,
            k4.index_select(0, gather_index),
            ks.index_select(0, gather_index),
            v4.index_select(0, gather_index),
            vs.index_select(0, gather_index),
        )

    def _freud_kv4_forward_paged(self, q, layer, forward_batch, topk_indices):
        """FREUD-ARC (29/10/2026) : decodage QSA sur un cache KV NVFP4, sans synchronisation CPU (graphes CUDA).

        Le noyau de rassemblement existant copie les seules lignes choisies : une fois les octets FP4 (vus en FP8 d'un
        octet, copie bit a bit), une fois les facteurs d'echelle ; le paquet est dequantifie en FP8 et le noyau
        d'attention recoit ce qu'il recoit avec un cache FP8 (memes tampons alignes, memes longueurs).
        """
        pool = self.token_to_kv_pool
        k4, v4, ks, vs = pool.get_raw_kv_buffer(layer.layer_id)
        metadata = self._resolve_metadata(forward_batch)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        batch, topk = topk_indices.shape
        sequence_lens = metadata.sequence_lengths
        device = q.device
        heads = k4.shape[1]
        head_dim = k4.shape[2] * 2
        req_indices = (
            metadata.row_req_pool_indices
            if metadata.row_req_pool_indices is not None
            else forward_batch.req_pool_indices
        )
        trtllm_decode = _resolve_trtllm_sparse_decode()
        cu_seqlens_q = None
        if trtllm_decode is not None:
            page = _TRTLLM_SPARSE_PAGE_SIZE
            pages_per_row = (topk + page - 1) // page
            stride = pages_per_row * page
            if metadata.is_cuda_graph:
                valid_counts = metadata.fa2_valid_counts
                if valid_counts is None:
                    raise RuntimeError("QSA CUDA graph metadata is incomplete")
            else:
                valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
            qwen_sparse_valid_counts_triton(
                sequence_lens, topk_indices, valid_counts, batch, topk
            )
            cu, block_tables = self._get_trtllm_sparse_tables(
                batch, pages_per_row, page, device
            )
            capacity_rows = (
                self._cuda_graph_max_tokens if metadata.is_cuda_graph else batch
            )
            capacity = max(capacity_rows, batch) * stride
        else:
            if metadata.is_cuda_graph:
                valid_counts = metadata.fa2_valid_counts
                cu = metadata.fa2_cu_seqlens_k
                cu_seqlens_q = metadata.fa2_cu_seqlens_q
                if valid_counts is None or cu is None or cu_seqlens_q is None:
                    raise RuntimeError("QSA CUDA graph FA2 metadata is incomplete")
            else:
                valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
                cu = torch.empty(batch + 1, dtype=torch.int32, device=device)
                cu_seqlens_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
            qwen_sparse_fa2_cu_seqlens_triton(
                sequence_lens, topk_indices, valid_counts, cu, batch, topk
            )
            capacity = (
                self._cuda_graph_max_tokens * topk
                if metadata.is_cuda_graph
                else batch * topk
            )
        e8 = torch.float8_e4m3fn
        p_k4, p_v4 = self._get_fa2_scratch(capacity, heads, k4.shape[2], e8, device)
        p_ks, p_vs = self._get_fa2_scratch(capacity, heads, ks.shape[2], e8, device)
        req_to_token = self.req_to_token_pool.req_to_token
        for source_k, source_v, out_k, out_v in (
            (k4.view(e8), v4.view(e8), p_k4, p_v4),
            (ks.view(e8), vs.view(e8), p_ks, p_vs),
        ):
            qwen_sparse_kv_extraction_compact_triton(
                source_k,
                source_v,
                req_to_token,
                req_indices,
                topk_indices,
                sequence_lens,
                cu,
                out_k,
                out_v,
                batch,
                topk,
            )
        packed_k, packed_v = self._freud_kv4_dequant(pool, layer, p_k4, p_ks, p_v4, p_vs)
        if trtllm_decode is not None:
            kc = (
                packed_k[: batch * stride]
                .view(-1, page, heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            vc = (
                packed_v[: batch * stride]
                .view(-1, page, heads, head_dim)
                .permute(0, 2, 1, 3)
            )
            if self._trtllm_workspace is None:
                self._trtllm_workspace = torch.zeros(
                    128 * 1024 * 1024, dtype=torch.uint8, device=device
                )
            output = trtllm_decode(
                query=q.contiguous(),
                kv_cache=(kc, vc),
                workspace_buffer=self._trtllm_workspace,
                block_tables=block_tables,
                seq_lens=valid_counts,
                max_seq_len=stride,
                bmm1_scale=layer.scaling,
                bmm2_scale=1.0,
            )
            return output.reshape(q.shape[0], -1)
        flash_attn_varlen_func = _resolve_flash_attn_varlen_func()
        output = flash_attn_varlen_func(
            q=q,
            k=packed_k,
            v=packed_v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu,
            max_seqlen_q=1,
            max_seqlen_k=topk,
            softmax_scale=layer.scaling,
            causal=True,
        )
        return output.reshape(q.shape[0], -1)

    def _forward_paged_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch,
        topk_indices: torch.Tensor,
    ) -> torch.Tensor:
        pool = self.token_to_kv_pool
        if q.is_cuda and _freud_kv4_pool(pool):
            return self._freud_kv4_forward_paged(q, layer, forward_batch, topk_indices)
        k_buffer = pool.get_key_buffer(layer.layer_id)
''',
       "decodage QSA en NVFP4")

C5c = (QSA,
       "            diagnostics.mark_before_kv_getters(layer.layer_id, pool)\n"
       "        k_buffer = pool.get_key_buffer(layer.layer_id)\n"
       "        v_buffer = pool.get_value_buffer(layer.layer_id)\n",
       "            diagnostics.mark_before_kv_getters(layer.layer_id, pool)\n"
       "        if _freud_kv4_pool(pool):  # FREUD-ARC : lu en NVFP4 par _freud_kv4_contexte\n"
       "            k_buffer = v_buffer = None\n"
       "        else:\n"
       "            k_buffer = pool.get_key_buffer(layer.layer_id)\n"
       "            v_buffer = pool.get_value_buffer(layer.layer_id)\n",
       "prefill : lecteurs")
C5d = (QSA,
       "            k_buffer.index_select(0, gather_index),\n"
       "            v_buffer.index_select(0, gather_index),\n",
       "            *self._freud_kv4_contexte(pool, layer, k_buffer, v_buffer, gather_index),\n",
       "prefill : contexte")

CORRECTIFS = [C1, C2a, C2b, C3, C4, C5a, C5b, C5c, C5d]


def applique(racine_sglang):
    """Applique tous les correctifs sous racine_sglang (le dossier du paquet `sglang`). Atomique : verifie tout avant
    d'ecrire. Rend la liste des messages ; leve RuntimeError (rien d'ecrit) si un texte attendu manque."""
    textes, messages = {}, []
    for rel, ancien, nouveau, nom in CORRECTIFS:
        chemin = os.path.join(racine_sglang, *rel.split("/"))
        if chemin not in textes:
            textes[chemin] = open(chemin, encoding="utf-8").read()
        t = textes[chemin]
        if t.count(nouveau) == 1 and t.count(ancien) == 0:
            messages.append("deja applique : %s" % nom)
            continue
        if t.count(ancien) != 1:
            raise RuntimeError("FREUD-ARC KV4 : texte attendu %d fois (et non 1) pour « %s » dans %s"
                               % (t.count(ancien), nom, rel))
        textes[chemin] = t.replace(ancien, nouveau)
        messages.append("applique : %s" % nom)
    for chemin, t in textes.items():
        compile(t, chemin, "exec")             # aucune ecriture si un fichier corrige ne compile pas
    for chemin, t in textes.items():
        with open(chemin, "w", encoding="utf-8") as f:
            f.write(t)
    return messages


if __name__ == "__main__":
    racine = sys.argv[1]
    for m in applique(racine):
        print(m)
    for rel in sorted({c[0] for c in CORRECTIFS}):
        py_compile.compile(os.path.join(racine, *rel.split("/")), doraise=True)
    print("compilation : OK")
