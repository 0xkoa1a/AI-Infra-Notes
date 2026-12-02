<script setup lang="ts">
import { computed, ref } from "vue"

const tileM = ref(128)
const tileN = ref(64)
const tileD = ref(128)
const warpCount = ref(4)
const qSize = computed(() => tileM.value * tileD.value * 2 / 1024)
const kvSize = computed(() => tileN.value * tileD.value * 4 / 1024)
const scoreSize = computed(() => tileM.value * tileN.value * 4 / 1024)
const outSize = computed(() => tileM.value * tileD.value * 4 / 1024)
const regMin = computed(() => (tileM.value * tileN.value + tileM.value * tileD.value) / (32 * warpCount.value))
</script>

<template>
  <figure class="fa12-figure" aria-label="FA2 Tile 资源占用估算">
    <strong class="title">FA2 Tile 资源占用估算</strong>
    <div class="grid cols-2">
      <div class="cell">
        <label for="fa12-tileM">BLOCK_M / Bq</label>
        <select id="fa12-tileM" v-model.number="tileM">
          <option v-for="n in [32, 64, 128, 256]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
      <div class="cell">
        <label for="fa12-tileN">BLOCK_N / Bk</label>
        <select id="fa12-tileN" v-model.number="tileN">
          <option v-for="n in [32, 64, 128, 256]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
      <div class="cell">
        <label for="fa12-tileD">Head dimension</label>
        <select id="fa12-tileD" v-model.number="tileD">
          <option v-for="n in [64, 128, 256]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
      <div class="cell">
        <label for="fa12-warpCount">Warps per CTA</label>
        <select id="fa12-warpCount" v-model.number="warpCount">
          <option v-for="n in [4, 8]" :key="n" :value="n">{{ n }}</option>
        </select>
      </div>
    </div>
    <hr />
    <template v-for="a in [{name:'Q tile · FP16',n:qSize,c:'var(--infra-execution)'},{name:'K + V tile · FP16',n:kvSize,c:'var(--infra-execution)'},{name:'Score tile · FP32',n:scoreSize,c:'var(--infra-token-flow)'},{name:'O accumulator · FP32',n:outSize,c:'var(--infra-token-flow)'}]" :key="a.name">
      <div class="row">
        <span class="text">{{ a.name }}</span>
        <span class="spacer" aria-hidden="true"></span>
        <span class="text medium">{{ a.n.toFixed(0) }} KiB</span>
      </div>
      <div style="height: 12px; background: var(--fa-track); overflow: hidden; border-radius: 4px">
        <div style="height: 100%; border-radius: 4px" :style="{ width: `${a.n / Math.max(qSize, kvSize, scoreSize, outSize) * 100}%`, background: a.c }"></div>
      </div>
    </template>
    <hr />
    <div class="grid cols-2">
      <div class="cell">
        <span class="caption">Q/K/V 单缓冲容量</span>
        <strong class="title metric">{{ qSize + kvSize }} KiB</strong>
      </div>
      <div class="cell">
        <span class="caption">Score + O 的平均寄存器需求</span>
        <strong :class="{ danger: regMin > 255 }" class="title metric">{{ regMin.toFixed(0) }}</strong>
        <span class="caption">32-bit registers / thread</span>
      </div>
    </div>
    <template v-if="regMin > 255">
      <span class="text danger">如果同时完整持有这两个 FP32 tile，平均寄存器需求已超过 Ampere 每线程 255 个寄存器的上限，需要调整 tile、warp 数量或数据存活策略。</span>
    </template>
    <span class="caption">这是根据张量形状计算的容量模型，并非编译后的资源占用。未计入额外 fragment、Softmax 状态、地址寄存器、padding、双缓冲和寄存器复用。</span>
  </figure>
</template>
