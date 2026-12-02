<script setup lang="ts">
import { computed, ref } from "vue"

const batch = ref(1)
const heads = ref(16)
const seq = ref(8192)
const bq = ref(128)
const cta1 = computed(() => batch.value * heads.value)
const cta2 = computed(() => cta1.value * Math.ceil(seq.value / bq.value))
</script>

<template>
  <figure class="fa12-figure" aria-label="交互演示：FA1 与 FA2 的 CTA 并行度">
    <strong class="title">交互演示：FA1 与 FA2 的 CTA 并行度</strong>
    <div class="grid cols-3">
      <div class="cell">
        <label for="fa12-batch">Batch size</label>
        <select id="fa12-batch" v-model.number="batch">
          <option v-for="n in [1, 2, 4, 8]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
      <div class="cell">
        <label for="fa12-heads">Heads</label>
        <select id="fa12-heads" v-model.number="heads">
          <option v-for="n in [8, 16, 32, 64]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
      <div class="cell">
        <label for="fa12-bq">Q tile size</label>
        <select id="fa12-bq" v-model.number="bq">
          <option v-for="n in [32, 64, 128, 256]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
    </div>
    <div class="row">
      <label for="fa12-sequence">Sequence length</label>
      <span class="spacer" aria-hidden="true"></span>
      <strong>{{ seq.toLocaleString("en-US") }}</strong>
    </div>
    <input type="range" id="fa12-sequence" v-model.number="seq" min="128" max="16384" step="128" />
    <hr />
    <template v-for="item in [{name:'FlashAttention v1',n:cta1,c:'var(--infra-token-flow)'},{name:'FlashAttention v2',n:cta2,c:'var(--infra-execution)'}]" :key="item.name">
      <div class="row">
        <strong>{{ item.name }}</strong>
        <span class="spacer" aria-hidden="true"></span>
        <strong class="title metric">{{ item.n.toLocaleString("en-US") }}</strong>
        <span class="caption">CTAs</span>
      </div>
      <svg viewBox="0 0 324 66" width="100%" role="img" aria-label="交互演示：FA1 与 FA2 的 CTA 并行度">
        <template v-for="i in Array.from({ length: 108 }, (_, i) => i)" :key="i">
          <rect :x="2 + (i % 27) * 12" :y="2 + Math.floor(i / 27) * 16" width="9" height="12" rx="1.7" :fill="i &lt; item.n ? item.c : 'currentColor'" :fill-opacity="i &lt; item.n ? .85 : .08" />
        </template>
      </svg>
      <span class="caption">108 个 SM 中最多有 {{ Math.min(108, item.n) }} 个可以分到 CTA，覆盖率上限 {{ (Math.min(108, item.n) / 108 * 100).toFixed(1) }}%</span>
    </template>
    <span class="caption">每个方块代表 A100 的一个 SM。此处只展示 grid size 对 SM 覆盖率的影响；实际 occupancy 还受到寄存器、共享内存、每 CTA 的 warp 数量等因素限制。</span>
  </figure>
</template>
