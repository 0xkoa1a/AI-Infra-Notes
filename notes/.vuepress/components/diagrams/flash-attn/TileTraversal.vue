<script setup lang="ts">
import { ref } from "vue"

const v1Step = ref(0)
</script>

<template>
  <figure class="fa12-figure" aria-label="FlashAttention v1 的遍历顺序">
    <div class="row">
      <strong class="title">FlashAttention v1 的遍历顺序</strong>
      <span class="spacer" aria-hidden="true"></span>
      <span class="caption">Step {{ v1Step + 1 }} / 16</span>
    </div>
    <svg viewBox="0 0 320 223" width="100%" role="img" aria-label="FlashAttention v1 的遍历顺序">
      <g font-size="11" fill="currentColor" text-anchor="middle">
        <text x="147" y="12">KV blocks →</text>
        <template v-for="j in [0, 1, 2, 3]" :key="j">
          <text :x="81 + j * 44" y="30" :font-weight="j === Math.floor(v1Step / 4) ? '600' : '400'">KV{{ j }}</text>
        </template>
        <template v-for="i in [0, 1, 2, 3]" :key="i">
          <text x="28" :y="58 + i * 42">Q{{ i }}</text>
          <text x="256" :y="58 + i * 42">O{{ i }}</text>
          <template v-for="j in [0, 1, 2, 3]" :key="j">
            <rect :x="61 + j * 44" :y="38 + i * 42" width="40" height="38" rx="3" :fill="j * 4 + i === v1Step ? 'var(--infra-weight-flow)' : j * 4 + i &lt; v1Step ? 'var(--infra-execution)' : 'currentColor'" :fill-opacity="j * 4 + i === v1Step ? .8 : j * 4 + i &lt; v1Step ? .22 : .035" :stroke="j * 4 + i === v1Step ? 'var(--infra-weight-flow)' : 'currentColor'" :stroke-opacity="j * 4 + i === v1Step ? 1 : .16" />
            <template v-if="j * 4 + i &lt; v1Step"><path :d="`M${74 + j * 44} ${57 + i * 42}l5 5l9 -10`" fill="none" stroke="var(--infra-execution)" stroke-width="1.8" /></template>
            <template v-if="j * 4 + i === v1Step"><text :x="81 + j * 44" :y="61 + i * 42" font-size="11">计算</text></template>
          </template>
          <rect x="241" :y="66 + i * 42" width="46" height="5" rx="2.5" fill="currentColor" fill-opacity=".10" />
          <rect x="241" :y="66 + i * 42" :width="46 * ([0, 1, 2, 3].filter(j => j * 4 + i &lt;= v1Step).length / 4)" height="5" rx="2.5" fill="var(--infra-execution)" />
        </template>
        <text x="150" y="218" font-size="10">外层固定 KV{{ Math.floor(v1Step / 4) }}，内层遍历 Q</text>
      </g>
    </svg>
    <input type="range" aria-label="FlashAttention v1 的遍历顺序" v-model.number="v1Step" min="0" max="15" step="1" />
    <div class="row">
      <button type="button" :disabled="v1Step === 0" @click="v1Step = Math.max(0, v1Step - 1)"><span aria-hidden="true">‹</span> 上一步</button>
      <span class="spacer" aria-hidden="true"></span>
      <button type="button" @click="v1Step = v1Step === 15 ? 0 : v1Step + 1">{{ v1Step === 15 ? "重新演示" : "下一步" }} <span aria-hidden="true">›</span></button>
    </div>
    <span class="caption">当前 KV tile 驻留片上，依次更新各个 Q tile 对应的部分输出。</span>
  </figure>
</template>
