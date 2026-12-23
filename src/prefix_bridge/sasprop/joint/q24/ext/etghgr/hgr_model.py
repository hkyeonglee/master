"""q24/ext/etghgr/hgr_model.py (12-22, 사용자 지시): ETEGRec 공동 학습 틀(공식 Trainer: 토크나이저·추천기 교대 학습 + 정렬 손실 2종)에 넣을 HGR 생성기.
공식 Model(model.py)을 상속해 입출력 규약(수준별 코드 embedding 표 4개 = encoder 입력·decoder 입력·출력 사영 공유, 수준별 256 코드 logits, enc_adapter·dec_adapter, semantic_embedding, my_beam_search)은 그대로 두고
T5 encoder–decoder 연산만 HGR 구조로 바꾼다. 구조 코드는 q20/lib20.py의 HP 경로(enc_hier·mems·hca·dec_hier·t5_self)를 옮긴 것이다(chk_port.py가 같은 가중치에서 lib20 HP와 출력이 같은지 대조).
  IPE: 상품마다 코드 4개에 causal self-attention(T5 블록 intra개) → h_1..h_4, z = h_4
  ICE: z 열에 bidirectional self-attention(T5 블록 inter개, 상품 거리 상대 위치) → r
  decoder: 표준 masked self-attention + 계층형 cross-attention(HCA: 상품 단위 a = 기존 q·k·v, 코드 단위 b = qc·kc·vc, 공유 W_O) + FFN
정렬 손실 입력(사용자 승인 12-22): 열–상품 정렬(SIA)의 열 표현 = ICE 출력 r의 유효 상품 평균(공식은 encoder 출력 전 token 평균), 선호–의미 정렬(PSA) = decoder 첫 자리 hidden(공식과 같음).
encoder 출력 = [r(n); h(4n)] [B, 5n, d]. forward(encoder_outputs=..)와 get_encoder()가 공식 my_beam_search·etg_lib.EtgStepper와 같은 호출 규약을 따른다(attention_mask는 token 단위 [B, 4n] 그대로)."""
import torch, torch.nn as nn, torch.nn.functional as F


def make_class(O):
    from transformers.modeling_outputs import BaseModelOutput
    QuantizeOutput = O.model.QuantizeOutput

    class HGRModel(O.model.Model):
        def __init__(self, config, model, inter_blocks, n_items, code_length=1, code_number=256):
            super().__init__(config, model, n_items, code_length, code_number)   # 공식 초기화(self.apply(_init_weights): Linear·Embedding N(0, 0.02))까지 끝난 상태
            c = model.config; inner = c.num_heads * c.d_kv; nl = len(model.decoder.block)
            self.inter = inter_blocks
            self.ln_c = type(model.encoder.final_layer_norm)(c.d_model, eps=c.layer_norm_epsilon)   # 코드 단위 memory용 final layer norm(T5LayerNorm)
            self.qc = nn.ModuleList([nn.Linear(c.d_model, inner, bias=False) for _ in range(nl)]); self.kc = nn.ModuleList([nn.Linear(c.d_model, inner, bias=False) for _ in range(nl)])
            self.vc = nn.ModuleList([nn.Linear(c.d_model, inner, bias=False) for _ in range(nl)])
            for mod in (self.inter, self.qc, self.kc, self.vc): mod.apply(self._init_weights)   # 추가 부품도 공식 Model과 같은 초기화 규약
            self.get_encoder = lambda: self._encoder

        # ---- 구조(lib20 HP 경로)
        @staticmethod
        def t5_self(blk, h, pb, mask):
            sl = blk.layer[0]; a = sl.SelfAttention; N, S, _ = h.shape; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(h)
            def sh(t): return t.view(N, S, nh, dk).transpose(1, 2)
            q, k, v = sh(a.q(x_)), sh(a.k(x_)), sh(a.v(x_)); sc = ((q @ k.transpose(-1, -2)).float() + pb).masked_fill(~mask, float("-inf"))
            w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=a.training).to(v.dtype)
            h = h + sl.dropout(a.o((w @ v).transpose(1, 2).reshape(N, S, nh * dk))); return blk.layer[-1](h)

        def enc_hier(self, e, attn):
            st = self.model.encoder; Bn, L, d = e.shape; assert L % 4 == 0 and attn.shape == (Bn, L); n = L // 4; x = st.dropout(e).reshape(Bn * n, 4, d)
            pbi = st.block[0].layer[0].SelfAttention.compute_bias(4, 4, device=e.device).float(); mi = torch.ones(4, 4, dtype=torch.bool, device=e.device).tril()[None, None]
            for blk in st.block: x = self.t5_self(blk, x, pbi, mi)
            h = st.dropout(self.ln_c(x)).reshape(Bn, L, d); z = x[:, 3].reshape(Bn, n, d); im = attn[:, 3::4].bool()
            pbr = self.inter[0].layer[0].SelfAttention.compute_bias(n, n, device=e.device).float(); mr = im[:, None, None, :]
            for blk in self.inter: z = self.t5_self(blk, z, pbr, mr)
            r = st.dropout(st.final_layer_norm(z)); return torch.cat([r, h], 1)

        def hca(self, i, hidden, r, h, im):
            layer = self.model.decoder.block[i].layer[1]; a = layer.EncDecAttention; nh, dk = a.n_heads, a.key_value_proj_dim; R, T, _ = hidden.shape; n = r.shape[1]; hn = layer.layer_norm(hidden)
            qI = a.q(hn).view(R, T, nh, dk).transpose(1, 2); kI = a.k(r).view(R, n, nh, dk).transpose(1, 2); vI = a.v(r).view(R, n, nh, dk).transpose(1, 2)
            sI = (qI @ kI.transpose(-1, -2)).float().masked_fill(im[:, None, None, :] == 0, float("-inf")); aI = F.dropout(torch.softmax(sI, -1), p=a.dropout, training=layer.training).to(vI.dtype)
            qC = self.qc[i](hn).view(R, T, nh, dk).transpose(1, 2); kC = self.kc[i](h).view(R, n, 4, nh, dk).permute(0, 3, 1, 2, 4); vC = self.vc[i](h).view(R, n, 4, nh, dk).permute(0, 3, 1, 2, 4)
            sC = torch.einsum("rhtd,rhnjd->rhtnj", qC, kC).float(); bC = F.dropout(torch.softmax(sC, -1), p=a.dropout, training=layer.training).to(vC.dtype)   # 상품 안에서만 정규화
            oC = torch.einsum("rhtn,rhtnd->rhtd", aI, torch.einsum("rhtnj,rhnjd->rhtnd", bC, vC)); o = aI @ vI + oC
            return hidden + layer.dropout(a.o(o.transpose(1, 2).reshape(R, T, nh * dk)))

        def dec_hier(self, x, enc, attn):
            st = self.model.decoder; Bn, T, _ = x.shape; hd = st.dropout(x); a0 = st.block[0].layer[0].SelfAttention; n = attn.shape[1] // 4; r, h, im = enc[:, :n], enc[:, n:], attn[:, 3::4]
            assert enc.shape[1] == 5 * n
            pb = a0.compute_bias(T, T, device=x.device).float(); causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            for i, blk in enumerate(st.block):
                sl = blk.layer[0]; a = sl.SelfAttention; nh, dk = a.n_heads, a.key_value_proj_dim; x_ = sl.layer_norm(hd)
                def sh(t): return t.view(Bn, T, nh, dk).transpose(1, 2)
                q, k, v = sh(a.q(x_)), sh(a.k(x_)), sh(a.v(x_)); sc = ((q @ k.transpose(-1, -2)).float() + pb).masked_fill(~causal, float("-inf"))
                w = F.dropout(torch.softmax(sc, -1), p=a.dropout, training=a.training).to(v.dtype); hd = hd + sl.dropout(a.o((w @ v).transpose(1, 2).reshape(Bn, T, nh * dk)))
                hd = self.hca(i, hd, r, h, im); hd = blk.layer[2](hd)
            return st.dropout(st.final_layer_norm(hd))

        def _encoder(self, inputs_embeds=None, attention_mask=None, return_dict=True, **kw):
            return BaseModelOutput(last_hidden_state=self.enc_hier(inputs_embeds, attention_mask))

        # ---- 공식 Model.forward와 같은 입출력(encoder–decoder 연산만 교체)
        def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, labels=None, decoder_input_ids=None, decoder_inputs_embeds=None, encoder_outputs=None, **kwargs):
            if input_ids is not None: inputs_embeds = self.get_input_embeddings(input_ids, attention_mask)
            if decoder_input_ids is None and labels is None: decoder_input_ids = torch.zeros(input_ids.size(0), self.code_length).long().to(input_ids.device)
            elif decoder_input_ids is None and labels is not None: decoder_input_ids = self._shift_right(labels)
            if decoder_inputs_embeds is None and decoder_input_ids is not None:
                decoder_inputs_embeds = []
                for i in range(min(decoder_input_ids.shape[1], self.code_length)):
                    code_embedding = self.model.shared if i == 0 else self.token_embeddings[i - 1]
                    decoder_inputs_embeds.append(code_embedding(decoder_input_ids[:, i]))
                decoder_inputs_embeds = torch.stack(decoder_inputs_embeds, dim=1)
            enc = encoder_outputs.last_hidden_state if encoder_outputs is not None else self.enc_hier(inputs_embeds, attention_mask)
            decoder_outputs = self.dec_hier(decoder_inputs_embeds, enc, attention_mask)
            code_logits = torch.stack([torch.matmul(decoder_outputs[:, i], self.token_embeddings[i].weight.t()) for i in range(min(decoder_inputs_embeds.shape[1], self.code_length))], dim=1)
            n = attention_mask.shape[1] // 4; im = attention_mask[:, 3::4].bool(); r = enc[:, :n].clone(); r[~im] = 0   # SIA 열 표현: ICE 출력의 유효 상품 평균
            seq_last_latents = torch.sum(r, dim=1) / im.sum(dim=1).unsqueeze(1); seq_project_latents = self.enc_adapter(seq_last_latents)
            dec_latents = self.dec_adapter(decoder_outputs.clone()[:, 0, :])
            return QuantizeOutput(logits=code_logits, seq_latents=seq_last_latents, seq_project_latents=seq_project_latents, dec_latents=dec_latents)

    return HGRModel


BB = {"encoder_layers": 2, "hgr_inter_layers": 2, "decoder_layers": 4, "d_ff": 1024, "num_heads": 6}   # HGR 골격(IPE 2 + ICE 2 + decoder 4, d_ff 1024, 6헤드; d_model 128·d_kv 64·dropout 0.1은 공식 설정과 같음)


def build_models(O, cfg, n_items_plus1, sem_emb=None):
    """etg_lib.build_models와 같은 순서·인자. T5 encoder 블록 = IPE, 별도 T5의 encoder 블록 = ICE(첫 블록에 자기 상대 위치 표)."""
    from transformers import T5Config, T5ForConditionalGeneration
    kw = dict(d_model=cfg['d_model'], d_ff=cfg['d_ff'], num_heads=cfg['num_heads'], d_kv=cfg['d_kv'], dropout_rate=cfg['dropout_rate'], activation_function=cfg['activation_function'], vocab_size=1,
              pad_token_id=0, eos_token_id=300, decoder_start_token_id=0, feed_forward_proj=cfg['feed_forward_proj'], n_positions=cfg['max_length'])
    t5 = T5ForConditionalGeneration(config=T5Config(num_layers=cfg['encoder_layers'], num_decoder_layers=cfg['decoder_layers'], **kw))
    aux = T5ForConditionalGeneration(config=T5Config(num_layers=cfg['hgr_inter_layers'], num_decoder_layers=1, **kw)); inter = nn.ModuleList(list(aux.encoder.block)); del aux
    if not hasattr(t5, "_supports_cache_class"): t5._supports_cache_class = False
    model_rec = make_class(O)(config=cfg, model=t5, inter_blocks=inter, n_items=n_items_plus1, code_length=cfg['code_length'], code_number=cfg['code_num'])
    if sem_emb is not None:
        assert sem_emb.shape == (n_items_plus1 - 1, cfg['semantic_hidden_size']), sem_emb.shape
        model_rec.semantic_embedding.weight.data[1:] = torch.tensor(sem_emb).to(model_rec.semantic_embedding.weight.device)
    model_id = O.vq.RQVAE(config=cfg, in_dim=model_rec.semantic_hidden_size)
    return model_rec, model_id
