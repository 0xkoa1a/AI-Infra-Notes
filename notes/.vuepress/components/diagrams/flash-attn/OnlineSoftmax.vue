<script setup lang="ts">
import { computed, ref } from "vue"

const newMax = ref(3)
const alpha = computed(() => Math.exp(2 - Math.max(2, newMax.value)))
</script>

<template>
  <figure class="fa12-figure" aria-label="交互演示：最大值变化时的修正">
    <strong class="title">交互演示：最大值变化时的修正</strong>
    <span class="caption">已经处理的 scores 为 [0, 1, 2]。拖动滑块，改变新 block 的最大值。</span>
    <div class="row">
      <span class="text">新 block 的最大值</span>
      <span class="spacer" aria-hidden="true"></span>
      <strong class="title metric">{{ newMax.toFixed(1) }}</strong>
    </div>
    <input type="range" aria-label="新 block 的最大值" v-model.number="newMax" min="0" max="6" step="0.1" />
    <div class="grid cols-2">
      <div class="cell">
        <span class="caption">更新后的全局最大值 m′</span>
        <strong class="title metric">{{ Math.max(2, newMax).toFixed(2) }}</strong>
      </div>
      <div class="cell">
        <span class="caption">旧统计量的修正系数 α</span>
        <strong class="title metric">{{ alpha.toFixed(4) }}</strong>
      </div>
    </div>
    <svg viewBox="0 0 320 169" width="100%" role="img" aria-label="交互演示：最大值变化时的修正">
      <line x1="27" y1="133" x2="300" y2="133" stroke="currentColor" stroke-opacity=".35" />
      <template v-for="(s, i) in [0, 1, 2]" :key="i">
        <rect :x="45 + i * 87" :y="133 - 100 * Math.exp(s - 2)" width="28" :height="100 * Math.exp(s - 2)" rx="2" fill="var(--infra-token-flow)" fill-opacity=".25" stroke="var(--infra-token-flow)" />
        <rect :x="75 + i * 87" :y="133 - 100 * Math.exp(s - Math.max(2, newMax))" width="28" :height="100 * Math.exp(s - Math.max(2, newMax))" rx="2" fill="var(--infra-execution)" />
        <text :x="59 + i * 87" :y="125 - 100 * Math.exp(s - 2)" fill="currentColor" font-size="10" text-anchor="middle">{{ Math.exp(s - 2).toFixed(2) }}</text>
        <text :x="89 + i * 87" :y="125 - 100 * Math.exp(s - Math.max(2, newMax))" fill="currentColor" font-size="10" text-anchor="middle">{{ Math.exp(s - Math.max(2, newMax)).toFixed(2) }}</text>
        <text :x="74 + i * 87" y="150" fill="currentColor" font-size="11" text-anchor="middle">s = {{ s }}</text>
      </template>
    </svg>
    <div class="row legend">
      <div class="row"><div style="width: 10px; height: 10px; background: var(--infra-token-flow); border-radius: 4px"></div><span class="caption">修正前的指数值</span></div>
      <div class="row"><div style="width: 10px; height: 10px; background: var(--infra-execution); border-radius: 4px"></div><span class="caption">修正后的指数值</span></div>
    </div>
    <span class="text">旧指数和从 {{ (Math.exp(-2) + Math.exp(-1) + 1).toFixed(4) }} 变为 {{ ((Math.exp(-2) + Math.exp(-1) + 1) * alpha).toFixed(4) }}。所有旧指数值都乘以了相同的系数。</span>
  </figure>
</template>
