<script setup lang="ts">
import { ref } from "vue"

const causal = ref("causal")
const qTile = ref(4)
</script>

<template>
  <figure class="fa12-figure" aria-label="Causal Attention">
    <div class="segments" role="group" aria-label="Attention mask">
      <button v-for="mode in ['full', 'causal']" :key="mode" type="button" :aria-pressed="causal === mode" @click="causal = mode">{{ mode === 'full' ? 'Full Attention' : 'Causal Attention' }}</button>
    </div>
    <svg viewBox="0 0 330 301" width="100%" role="img" aria-label="Causal Attention">
      <g font-size="10" fill="currentColor" text-anchor="middle">
        <text x="166" y="15" font-weight="600">Key / Value sequence →</text>
        <template v-for="i in [0, 1, 2, 3, 4, 5, 6, 7]" :key="i">
          <text x="27" :y="52 + i * 29">Q{{ i }}</text>
          <text :x="55 + i * 29" y="32">{{ i }}</text>
          <template v-for="j in [0, 1, 2, 3, 4, 5, 6, 7]" :key="j">
            <template v-if="causal === 'causal' && j === i">
              <rect :x="42 + j * 29" :y="38 + i * 29" width="27" height="27" rx="2" fill="currentColor" fill-opacity=".04" stroke="currentColor" stroke-opacity=".15" />
              <path :d="`M${42 + j * 29} ${38 + i * 29}V${65 + i * 29}H${69 + j * 29}Z`" fill="var(--infra-weight-flow)" fill-opacity=".6" />
            </template><template v-else>
              <rect :x="42 + j * 29" :y="38 + i * 29" width="27" height="27" rx="2" :fill="causal === 'causal' && j > i ? 'currentColor' : 'var(--infra-execution)'" :fill-opacity="causal === 'causal' && j > i ? .035 : .36" stroke="currentColor" stroke-opacity=".12" />
              <template v-if="causal === 'causal' && j > i"><text :x="55 + j * 29" :y="55 + i * 29" opacity=".22">×</text></template>
            </template>
          </template>
        </template>
        <rect x="39" :y="35 + qTile * 29" width="236" height="32" rx="4" stroke="var(--infra-token-flow)" stroke-width="2" fill="none" />
        <text x="301" :y="55 + qTile * 29" fill="var(--infra-token-flow)" font-weight="600">CTA</text>
        <text x="164" y="288">当前 CTA 负责 Q{{ qTile }}</text>
      </g>
    </svg>
    <input type="range" aria-label="当前 CTA 负责的 Q tile" v-model.number="qTile" min="0" max="7" step="1" />
    <div class="grid cols-3">
      <div class="cell">
        <span class="caption">直接计算</span>
        <strong class="title metric success">{{ causal === "full" ? 8 : qTile }}</strong>
      </div>
      <div class="cell">
        <span class="caption">需要 mask</span>
        <strong class="title metric">{{ causal === "full" ? 0 : 1 }}</strong>
      </div>
      <div class="cell">
        <span class="caption">跳过 tile</span>
        <strong class="title metric">{{ causal === "full" ? 0 : 7 - qTile }}</strong>
      </div>
    </div>
    <hr />
    <span class="text">整个矩阵需要访问的 tile：<strong>{{ causal === "full" ? 64 : 36 }} / 64</strong></span>
    <span class="caption">假设 Q 和 KV 序列等长，且采用正方形 tile。</span>
  </figure>
</template>
