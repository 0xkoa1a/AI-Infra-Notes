<script setup lang="ts">
import { computed, ref, useId } from "vue"

const sliderId = useId()
const ticks = [1, 10, 100, 1000]
const peakTflops = 312
const bandwidthTBps = 2
const ridgeIntensity = peakTflops / bandwidthTBps

const logIntensity = ref(1.5)
const intensity = computed(() => 10 ** logIntensity.value)
const throughput = computed(() => Math.min(peakTflops, bandwidthTBps * intensity.value))
const utilization = computed(() => 100 * throughput.value / peakTflops)

const x = (flopsPerByte: number) => 48 + 94 * Math.log10(flopsPerByte)
const y = (tflops: number) => 212 - 62.5 * Math.log10(tflops)
const ridgeX = x(ridgeIntensity)
const ridgeY = y(peakTflops)
const pointX = computed(() => x(intensity.value))
const pointY = computed(() => y(throughput.value))
</script>

<template>
  <figure class="fa12-figure" aria-label="交互式 A100 Roofline Model">
    <strong class="title">交互式 A100 Roofline Model</strong>
    <svg viewBox="0 0 350 260" width="100%" role="img" aria-label="A100 Roofline，平衡点为 156 FLOP/B，峰值为 312 TFLOPS">
      <g v-for="tick in ticks" :key="tick" fill="currentColor" font-size="10">
        <line :x1="x(tick)" :x2="x(tick)" y1="24" y2="212" stroke="currentColor" stroke-opacity=".09" stroke-dasharray="3 3" />
        <text :x="x(tick)" y="229" text-anchor="middle">{{ tick }}</text>
        <line x1="48" x2="330" :y1="y(tick)" :y2="y(tick)" stroke="currentColor" stroke-opacity=".1" stroke-dasharray="3 3" />
        <text x="40" :y="y(tick) + 4" text-anchor="end">{{ tick }}</text>
      </g>
      <g fill="none">
        <path d="M48 24V212H330" stroke="currentColor" stroke-opacity=".5" />
        <path :d="`M48 ${y(bandwidthTBps)}L${ridgeX} ${ridgeY}`" stroke="var(--infra-weight-flow)" stroke-width="2.5" />
        <path :d="`M${ridgeX} ${ridgeY}H330`" stroke="var(--infra-execution)" stroke-width="2.5" />
        <path :d="`M${ridgeX} 212V${ridgeY}`" stroke="currentColor" stroke-opacity=".4" stroke-dasharray="4 3" />
      </g>
      <circle :cx="ridgeX" :cy="ridgeY" r="4" fill="currentColor" />
      <g fill="currentColor" font-size="10">
        <text x="48" y="13">TFLOPS</text>
        <text x="109" y="115" fill="var(--infra-weight-flow)" transform="rotate(-33 109 115)">HBM 带宽上限</text>
        <text x="328" y="46" text-anchor="end" fill="var(--infra-execution)">312 TFLOPS</text>
        <text :x="ridgeX - 5" y="32" text-anchor="end">平衡点：156 FLOP/B</text>
        <text x="190" y="251" text-anchor="middle">Arithmetic Intensity (FLOP/Byte)</text>
      </g>
      <path :d="`M${pointX} 212V${pointY}H48`" stroke="var(--infra-token-flow)" stroke-opacity=".7" stroke-dasharray="3 3" fill="none" />
      <circle :cx="pointX" :cy="pointY" r="6" fill="var(--infra-token-flow)" stroke="currentColor" stroke-width=".8" />
    </svg>
    <div class="row">
      <label :for="sliderId">算术强度（对数刻度）</label>
      <span class="spacer"></span>
      <strong>{{ intensity.toFixed(1) }} FLOP/B</strong>
    </div>
    <input :id="sliderId" v-model.number="logIntensity" type="range" min="0" max="3" step="0.01" :aria-valuetext="intensity.toFixed(1) + ' FLOP/B'" />
    <div class="grid cols-2">
      <div class="cell">
        <span class="caption">理论计算吞吐上限</span>
        <strong class="title metric">{{ throughput.toFixed(1) }} TFLOPS</strong>
      </div>
      <div class="cell">
        <span class="caption">Tensor Core 算力利用率上限</span>
        <strong class="title metric">{{ utilization.toFixed(1) }}%</strong>
      </div>
    </div>
    <span class="caption">当前瓶颈：<strong>{{ intensity < ridgeIntensity ? "Memory Bound（访存受限）" : "Compute Bound（计算受限）" }}</strong></span>
  </figure>
</template>
