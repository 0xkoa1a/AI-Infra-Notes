<script setup lang="ts">
import A100Roofline from "./flash-attn/A100Roofline.vue"
import OnlineSoftmax from "./flash-attn/OnlineSoftmax.vue"
import TileTraversal from "./flash-attn/TileTraversal.vue"
import CtaCoverage from "./flash-attn/CtaCoverage.vue"
import CausalTiles from "./flash-attn/CausalTiles.vue"
import TileResources from "./flash-attn/TileResources.vue"
import "./flash-attn/figures.scss"

type FigureView =
  | "attention"
  | "matrix-sizes"
  | "roofline"
  | "hbm"
  | "softmax"
  | "tiling"
  | "traversal"
  | "throughput"
  | "normalization"
  | "cta-partition"
  | "cta-coverage"
  | "sliced-k"
  | "sliced-q"
  | "forward"
  | "data-layout"
  | "causal"
  | "backward"
  | "resources"
  | "split-kv"
  | "efficiency"

defineProps<{ view: FigureView }>()

const warpColors = [
  "var(--infra-token-flow)",
  "var(--infra-execution)",
  "var(--infra-weight-flow)",
  "var(--infra-placement)",
]

const matrixSizes = [
  { n: "Q", s: "4 MiB", v: 4, c: "var(--infra-token-flow)" },
  { n: "K", s: "4 MiB", v: 4, c: "var(--infra-token-flow)" },
  { n: "V", s: "4 MiB", v: 4, c: "var(--infra-token-flow)" },
  { n: "S", s: "512 MiB", v: 512, c: "var(--infra-weight-flow)" },
  { n: "P", s: "512 MiB", v: 512, c: "var(--infra-weight-flow)" },
  { n: "O", s: "4 MiB", v: 4, c: "var(--infra-token-flow)" },
]

const memoryOperands = [
  { x: 43, t: "Q,K" },
  { x: 109, t: "S" },
  { x: 186, t: "P" },
  { x: 245, t: "V" },
  { x: 301, t: "O" },
]

const attentionStages = [
  { x: 19, w: 83, t: "GEMM 1" },
  { x: 125, w: 86, t: "Softmax" },
  { x: 234, w: 87, t: "GEMM 2" },
]

const forwardStages = [
  { y: 95, t: "Load Kⱼ, Vⱼ", sub: "Global Memory → Shared Memory", c: "var(--infra-execution)" },
  { y: 148, t: "GEMM 1: QᵢKⱼᵀ", sub: "Tensor Core · FP32 accumulator", c: "var(--infra-token-flow)" },
  { y: 201, t: "Online Softmax", sub: "Row max · exp · row sum · rescale", c: "var(--infra-weight-flow)" },
  { y: 254, t: "GEMM 2: P̃Vⱼ", sub: "Tensor Core · Accumulate into acc", c: "var(--infra-token-flow)" },
]

const kernelEfficiency = [
  { name: "FlashAttention v1", lo: 25, hi: 40, c: "var(--infra-token-flow)" },
  { name: "FlashAttention v2", lo: 50, hi: 73, c: "var(--infra-execution)" },
  { name: "Tensor Core 理论峰值", lo: 100, hi: 100, c: "var(--infra-diagram-muted)" },
]
</script>

<template>
  <figure v-if="view === 'attention'" class="fa12-figure" aria-label="标准 Attention 的计算过程">
    <svg viewBox="0 0 340 218" width="100%" role="img" aria-label="标准 Attention 的计算过程">
      <defs>
        <pattern id="qmat" width="9" height="9" patternUnits="userSpaceOnUse"><rect width="9" height="9" fill="var(--infra-token-flow)" fill-opacity=".20" /><path d="M9 0H0V9" fill="none" stroke="var(--infra-token-flow)" stroke-opacity=".55" stroke-width=".6" /></pattern>
        <pattern id="kmat" width="9" height="9" patternUnits="userSpaceOnUse"><rect width="9" height="9" fill="var(--infra-execution)" fill-opacity=".20" /><path d="M9 0H0V9" fill="none" stroke="var(--infra-execution)" stroke-opacity=".55" stroke-width=".6" /></pattern>
        <pattern id="smat" width="9" height="9" patternUnits="userSpaceOnUse"><rect width="9" height="9" fill="var(--infra-weight-flow)" fill-opacity=".20" /><path d="M9 0H0V9" fill="none" stroke="var(--infra-weight-flow)" stroke-opacity=".55" stroke-width=".6" /></pattern>
        <marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="currentColor" /></marker>
      </defs>
      <g font-size="11" fill="currentColor" text-anchor="middle">
        <text x="36" y="14" font-weight="600">Q</text><text x="109" y="14" font-weight="600">Kᵀ</text><text x="209" y="14" font-weight="600">S</text>
        <rect x="22" y="25" width="27" height="72" fill="url(#qmat)" stroke="var(--infra-token-flow)" />
        <rect x="73" y="25" width="72" height="27" fill="url(#kmat)" stroke="var(--infra-execution)" />
        <text x="60" y="43">×</text>
        <text x="35" y="112">N × d</text><text x="109" y="67">d × N</text>
        <path d="M150 43H168" fill="none" stroke="currentColor" marker-end="url(#arr)" />
        <rect x="173" y="25" width="72" height="72" fill="url(#smat)" stroke="var(--infra-weight-flow)" />
        <text x="209" y="112">N × N</text>
        <path d="M250 62H269" fill="none" stroke="currentColor" marker-end="url(#arr)" />
        <text x="296" y="57" font-size="10">Row-wise</text><text x="296" y="70" font-size="10">Softmax</text>
        <path d="M296 78V103Q296 119 278 119H68Q50 119 50 132" fill="none" stroke="currentColor" stroke-opacity=".6" marker-end="url(#arr)" />
        <text x="50" y="143" font-weight="600">P</text>
        <rect x="18" y="150" width="64" height="64" fill="url(#smat)" stroke="var(--infra-weight-flow)" />
        <text x="99" y="182">×</text>
        <text x="125" y="143" font-weight="600">V</text>
        <rect x="113" y="150" width="24" height="64" fill="url(#kmat)" stroke="var(--infra-execution)" />
        <path d="M151 182H179" fill="none" stroke="currentColor" marker-end="url(#arr)" />
        <text x="205" y="143" font-weight="600">O</text>
        <rect x="193" y="150" width="24" height="64" fill="url(#qmat)" stroke="var(--infra-token-flow)" />
        <text x="278" y="166" fill="var(--infra-weight-flow)">S、P 为平方级</text>
        <text x="278" y="181" fill="var(--infra-weight-flow)">中间矩阵</text>
        <text x="278" y="200" font-size="10" opacity=".75">O 为线性级输出</text>
      </g>
    </svg>
    <span class="caption">标准 Attention 的两个 GEMM 中间存在一个沿行归约的 Softmax。</span>
  </figure>
  <figure v-else-if="view === 'matrix-sizes'" class="fa12-figure" aria-label="单个 Attention Head 的矩阵大小">
    <strong class="title">单个 Attention Head 的矩阵大小</strong>
    <template v-for="a in matrixSizes" :key="a.n">
      <div class="row">
        <span class="text medium" style="width: 24px">{{ a.n }}</span>
        <div style="flex: 1">
          <div style="height: 15px; background: var(--fa-track); overflow: hidden; border-radius: 4px">
            <div style="height: 100%; border-radius: 4px" :style="{ width: `${a.v / 512 * 100}%`, background: a.c }"></div>
          </div>
        </div>
        <span class="text" style="width: 72px; text-align: end">{{ a.s }}</span>
      </div>
    </template>
    <hr />
    <div class="grid cols-2">
      <div class="cell">
        <span class="caption">输入与输出总大小</span>
        <strong class="title metric">16 MiB</strong>
      </div>
      <div class="cell">
        <span class="caption">中间矩阵 S、P 大小之和</span>
        <strong class="title metric">1 GiB</strong>
      </div>
    </div>
  </figure>
  <A100Roofline v-else-if="view === 'roofline'" />
  <figure v-else-if="view === 'hbm'" class="fa12-figure" aria-label="HBM / Global Memory">
    <svg viewBox="0 0 340 232" width="100%" role="img" aria-label="HBM / Global Memory">
      <defs><marker id="da" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" fill="none" stroke="currentColor" /></marker></defs>
      <rect x="8" y="9" width="324" height="65" rx="6" fill="var(--infra-weight-flow)" fill-opacity=".08" stroke="var(--infra-weight-flow)" stroke-opacity=".6" />
      <rect x="8" y="149" width="324" height="65" rx="6" fill="var(--infra-token-flow)" fill-opacity=".08" stroke="var(--infra-token-flow)" stroke-opacity=".6" />
      <g font-size="11" fill="currentColor" text-anchor="middle">
        <text x="170" y="25" font-weight="600">HBM / Global Memory</text>
        <template v-for="a in memoryOperands" :key="a.x">
          <rect :x="a.x - 19" y="36" width="38" height="27" rx="3" :fill="a.t === 'S' || a.t === 'P' ? 'var(--infra-weight-flow)' : 'var(--infra-token-flow)'" fill-opacity=".18" :stroke="a.t === 'S' || a.t === 'P' ? 'var(--infra-weight-flow)' : 'var(--infra-token-flow)'" />
          <text :x="a.x" y="53">{{ a.t }}</text>
        </template>
        <text x="170" y="164" font-weight="600">SM / Registers / Shared Memory</text>
        <template v-for="a in attentionStages" :key="a.x">
          <rect :x="a.x" y="175" :width="a.w" height="27" rx="4" fill="var(--infra-token-flow)" fill-opacity=".15" stroke="var(--infra-token-flow)" />
          <text :x="a.x + a.w / 2" y="192">{{ a.t }}</text>
        </template>
      </g>
      <g fill="none" stroke="var(--infra-token-flow)" stroke-width="1.5" marker-end="url(#da)">
        <path d="M43 65V174" /><path d="M245 65V174" /><path d="M301 174V65" />
      </g>
      <g fill="none" stroke="var(--infra-weight-flow)" stroke-width="2" marker-end="url(#da)">
        <path d="M81 174V102H102V65" />
        <path d="M117 65V123H147V174" />
        <path d="M183 174V65" />
        <path d="M195 65V102H267V174" />
      </g>
      <text x="99" y="92" fill="var(--infra-weight-flow)" font-size="9">write S</text>
      <text x="122" y="139" fill="var(--infra-weight-flow)" font-size="9">read S</text>
      <text x="190" y="91" fill="var(--infra-weight-flow)" font-size="9">write P</text>
      <text x="233" y="115" fill="var(--infra-weight-flow)" font-size="9">read P</text>
    </svg>
    <span class="caption">橙色箭头表示两个大型中间矩阵的读写。这些数据只服务于当前 Attention 运算。</span>
  </figure>
  <OnlineSoftmax v-else-if="view === 'softmax'" />
  <figure v-else-if="view === 'tiling'" class="fa12-figure" aria-label="Tiling：将 Attention 分解为小矩阵运算">
    <svg viewBox="0 0 340 254" width="100%" role="img" aria-label="Tiling：将 Attention 分解为小矩阵运算">
      <g font-size="11" text-anchor="middle" fill="currentColor">
        <text x="39" y="40" font-weight="600">Q</text>
        <text x="158" y="14" font-weight="600">Kᵀ</text>
        <text x="158" y="56">S = QKᵀ</text>
        <text x="277" y="56" font-weight="600">O</text>
        <template v-for="i in [0, 1, 2, 3]" :key="i">
          <rect x="19" :y="67 + i * 32" width="40" height="30" fill="var(--infra-token-flow)" :fill-opacity="i === 2 ? .65 : .10" stroke="var(--infra-token-flow)" stroke-opacity=".65" />
          <text x="39" :y="86 + i * 32">Q{{ i }}</text>
          <rect :x="92 + i * 32" y="24" width="30" height="25" fill="var(--infra-execution)" :fill-opacity="i === 1 ? .6 : .10" stroke="var(--infra-execution)" stroke-opacity=".65" />
          <text :x="107 + i * 32" y="40">K{{ i }}</text>
          <rect x="255" :y="67 + i * 32" width="43" height="30" fill="var(--infra-token-flow)" :fill-opacity="i === 2 ? .65 : .10" stroke="var(--infra-token-flow)" stroke-opacity=".65" />
          <text x="276" :y="86 + i * 32">O{{ i }}</text>
          <template v-for="j in [0, 1, 2, 3]" :key="j">
            <rect :x="92 + j * 32" :y="67 + i * 32" width="30" height="30" :fill="i === 2 && j === 1 ? 'var(--infra-weight-flow)' : i === 2 ? 'var(--infra-token-flow)' : j === 1 ? 'var(--infra-execution)' : 'currentColor'" :fill-opacity="i === 2 && j === 1 ? .8 : i === 2 || j === 1 ? .12 : .025" stroke="currentColor" stroke-opacity=".16" />
            <template v-if="i === 2 && j === 1"><text :x="107 + j * 32" :y="86 + i * 32" font-size="10">S₂₁</text></template>
          </template>
        </template>
        <path d="M59 146H90M139 49V130M220 146H253" stroke="currentColor" stroke-dasharray="4 3" opacity=".55" fill="none" />
        <text x="156" y="212" font-size="11">Bq × Bk</text>
        <text x="39" y="212" font-size="11">Bq × d</text>
        <text x="276" y="212" font-size="11">Bq × d</text>
        <rect x="16" y="226" width="11" height="11" rx="2" fill="var(--infra-weight-flow)" fill-opacity=".8" />
        <text x="33" y="235" text-anchor="start" font-size="10">当前正在片上计算的 score tile</text>
      </g>
    </svg>
    <span class="caption">每个 score tile 对一组 query 的输出产生部分贡献。处理完对应行上的全部 KV tile，就能得到完整的输出。</span>
  </figure>
  <TileTraversal v-else-if="view === 'traversal'" />
  <figure v-else-if="view === 'throughput'" class="fa12-figure" aria-label="Tensor Core FP16/BF16 与 CUDA Core FP32">
    <div class="row">
      <span class="text">Tensor Core FP16/BF16</span>
      <span class="spacer" aria-hidden="true"></span>
      <strong>312 TFLOPS</strong>
    </div>
    <div style="height: 23px; background: var(--infra-token-flow); border-radius: 4px"></div>
    <div class="row">
      <span class="text">CUDA Core FP32</span>
      <span class="spacer" aria-hidden="true"></span>
      <strong>19.5 TFLOPS</strong>
    </div>
    <div style="height: 23px; background: var(--fa-track); overflow: hidden; border-radius: 4px">
      <div style="height: 100%; width: 6.25%; background: var(--infra-weight-flow); border-radius: 4px"></div>
    </div>
    <span class="caption">两种计算资源的理论 FLOP 吞吐相差 16 倍，实际指数运算、归约和除法还具有不同的吞吐与延迟特征。</span>
  </figure>
  <figure v-else-if="view === 'normalization'" class="fa12-figure" aria-label="减少 Non-matmul FLOPs">
    <svg viewBox="0 0 340 207" width="100%" role="img" aria-label="减少 Non-matmul FLOPs">
      <g font-size="11" fill="currentColor" text-anchor="middle">
        <text x="11" y="15" text-anchor="start" font-weight="600">FA1</text>
        <template v-for="i in [0, 1, 2]" :key="i">
          <rect :x="10 + 110 * i" y="26" width="94" height="27" rx="4" fill="var(--infra-token-flow)" fill-opacity=".15" stroke="var(--infra-token-flow)" />
          <text :x="57 + 110 * i" y="43">KV tile {{ i }}</text>
          <rect :x="10 + 110 * i" y="58" width="94" height="25" rx="4" fill="var(--infra-weight-flow)" fill-opacity=".15" stroke="var(--infra-weight-flow)" />
          <text :x="57 + 110 * i" y="74" font-size="10">修正 + 归一化</text>
          <template v-if="i !== 2"><text :x="112 + 110 * i" y="42">→</text></template>
        </template>
        <text x="11" y="109" text-anchor="start" font-weight="600">FA2</text>
        <template v-for="i in [0, 1, 2]" :key="i">
          <rect :x="10 + 110 * i" y="120" width="94" height="27" rx="4" fill="var(--infra-token-flow)" fill-opacity=".15" stroke="var(--infra-token-flow)" />
          <text :x="57 + 110 * i" y="137">KV tile {{ i }}</text>
          <rect :x="10 + 110 * i" y="152" width="94" height="25" rx="4" fill="var(--infra-execution)" fill-opacity=".12" stroke="var(--infra-execution)" />
          <text :x="57 + 110 * i" y="168" font-size="10">修正 accumulator</text>
          <template v-if="i !== 2"><text :x="112 + 110 * i" y="136">→</text></template>
        </template>
        <path d="M277 177V183" stroke="currentColor" fill="none" />
        <rect x="230" y="183" width="94" height="21" rx="4" fill="var(--infra-weight-flow)" fill-opacity=".15" stroke="var(--infra-weight-flow)" />
        <text x="277" y="197" font-size="10">最终归一化</text>
      </g>
    </svg>
  </figure>
  <figure v-else-if="view === 'cta-partition'" class="fa12-figure" aria-label="CTA 间并行：交换循环顺序">
    <svg viewBox="0 0 340 211" width="100%" role="img" aria-label="CTA 间并行：交换循环顺序">
      <g font-size="11" fill="currentColor" text-anchor="middle">
        <text x="84" y="15" font-weight="600">FA1：一个 Head</text>
        <text x="255" y="15" font-weight="600">FA2：一个 Head</text>
        <text x="84" y="36">KV →</text>
        <text x="255" y="36">KV →</text>
        <template v-for="i in [0, 1, 2, 3]" :key="i">
          <template v-for="j in [0, 1, 2, 3]" :key="j">
            <rect :x="26 + j * 29" :y="44 + i * 29" width="27" height="27" rx="2" fill="var(--infra-token-flow)" fill-opacity=".35" stroke="var(--infra-token-flow)" />
            <rect :x="196 + j * 29" :y="44 + i * 29" width="27" height="27" rx="2" :fill="warpColors[i]" fill-opacity=".4" :stroke="warpColors[i]" />
          </template>
          <text x="16" :y="61 + i * 29" font-size="9">Q{{ i }}</text>
          <text x="186" :y="61 + i * 29" font-size="9">Q{{ i }}</text>
          <text x="326" :y="61 + i * 29" font-size="9">CTA{{ i }}</text>
        </template>
        <template v-for="i in [0, 1, 2, 3]" :key="i">
          <path :d="`M${39 + i * 29} 50V150`" stroke="var(--infra-token-flow)" stroke-width="1.5" fill="none" />
          <path :d="`M${35 + i * 29} 145L${39 + i * 29} 151L${43 + i * 29} 145`" stroke="var(--infra-token-flow)" fill="none" />
          <path :d="`M202 ${57 + i * 29}H303`" :stroke="warpColors[i]" stroke-width="1.8" fill="none" />
          <path :d="`M298 ${53 + i * 29}L304 ${57 + i * 29}L298 ${61 + i * 29}`" :stroke="warpColors[i]" fill="none" />
        </template>
        <text x="84" y="177">1 个 CTA</text>
        <text x="84" y="192" opacity=".7" font-size="10">遍历整个矩阵</text>
        <text x="255" y="177">4 个 CTA</text>
        <text x="255" y="192" opacity=".7" font-size="10">各自负责一组完整的行</text>
      </g>
    </svg>
    <span class="caption">不同颜色代表不同 CTA。v2 的各个 CTA 无需交换 Softmax 状态，也无需对输出进行跨 CTA 归约。</span>
  </figure>
  <CtaCoverage v-else-if="view === 'cta-coverage'" />
  <figure v-else-if="view === 'sliced-k'" class="fa12-figure" aria-label="Sliced-K">
    <svg viewBox="0 0 340 253" width="100%" role="img" aria-label="Sliced-K">
      <g fill="currentColor" text-anchor="middle" font-size="11">
        <text x="42" y="19" font-weight="600">Q</text>
        <rect x="10" y="26" width="64" height="88" rx="3" fill="var(--infra-token-flow)" fill-opacity=".16" stroke="var(--infra-token-flow)" />
        <text x="42" y="66">全部</text><text x="42" y="81">warps</text>
        <text x="85" y="68">×</text>
        <text x="154" y="19" font-weight="600">Kᵀ</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect :x="96 + i * 29" y="26" width="27" height="48" rx="2" :fill="c" fill-opacity=".45" :stroke="c" />
          <text :x="109 + i * 29" y="54" font-size="10">W{{ i }}</text>
        </template>
        <text x="223" y="68">=</text>
        <text x="282" y="19" font-weight="600">S / P</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect :x="236 + i * 23" y="26" width="21" height="88" rx="2" :fill="c" fill-opacity=".45" :stroke="c" />
          <text :x="246 + i * 23" y="74" font-size="9">W{{ i }}</text>
        </template>
        <path d="M238 119H326M238 119V115M326 119V115" stroke="currentColor" stroke-opacity=".7" fill="none" />
        <text x="280" y="133" font-size="10">同行跨 warp 归约</text>
        <text x="170" y="153" font-weight="600">各 warp 计算 P × V 的部分输出</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect :x="25 + i * 80" y="162" width="50" height="38" rx="3" :fill="c" fill-opacity=".3" :stroke="c" />
          <text :x="50 + i * 80" y="184">O{{ i }}</text>
          <path :d="`M${50 + i * 80} 200V207L170 219`" fill="none" :stroke="c" stroke-width="1.4" />
        </template>
        <rect x="111" y="219" width="118" height="28" rx="4" fill="var(--infra-weight-flow)" fill-opacity=".15" stroke="var(--infra-weight-flow)" />
        <text x="170" y="236" font-size="10">Shared Memory 归约</text>
      </g>
    </svg>
  </figure>
  <figure v-else-if="view === 'sliced-q'" class="fa12-figure" aria-label="Sliced-Q">
    <svg viewBox="0 0 340 240" width="100%" role="img" aria-label="Sliced-Q">
      <g fill="currentColor" text-anchor="middle" font-size="11">
        <text x="42" y="19" font-weight="600">Q</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect x="10" :y="26 + i * 22" width="64" height="20" rx="2" :fill="c" fill-opacity=".4" :stroke="c" />
          <text x="42" :y="40 + i * 22" font-size="10">Warp {{ i }}</text>
        </template>
        <text x="85" y="68">×</text>
        <text x="154" y="19" font-weight="600">Kᵀ</text>
        <rect x="96" y="26" width="116" height="48" rx="3" fill="var(--infra-token-flow)" fill-opacity=".13" stroke="var(--infra-token-flow)" />
        <text x="154" y="54">全部 warps</text>
        <text x="223" y="68">=</text>
        <text x="282" y="19" font-weight="600">S / P</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect x="236" :y="26 + i * 22" width="92" height="20" rx="2" :fill="c" fill-opacity=".4" :stroke="c" />
          <text x="282" :y="40 + i * 22" font-size="10">Warp {{ i }}</text>
        </template>
        <text x="170" y="133" font-weight="600">各 warp 独立完成 Softmax 和 PV</text>
        <template v-for="(c, i) in warpColors" :key="i">
          <rect :x="24 + i * 80" y="145" width="52" height="26" rx="3" :fill="c" fill-opacity=".3" :stroke="c" />
          <text :x="50 + i * 80" y="162">O{{ i }}</text>
          <path :d="`M${50 + i * 80} 171V179L170 ${187 + i * 11}`" :stroke="c" stroke-width="1.4" fill="none" opacity=".7" />
          <rect x="120" :y="185 + i * 12" width="100" height="11" rx="1" :fill="c" fill-opacity=".45" :stroke="c" />
        </template>
        <text x="277" y="212" font-size="10">直接拼接</text>
        <text x="277" y="225" font-size="10">无需归约</text>
      </g>
    </svg>
  </figure>
  <figure v-else-if="view === 'forward'" class="fa12-figure" aria-label="FA2 Forward">
    <svg viewBox="0 0 340 402" width="100%" role="img" aria-label="FA2 Forward">
      <defs><marker id="fa2arr" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6" stroke="currentColor" fill="none" /></marker></defs>
      <rect x="8" y="5" width="324" height="44" rx="6" fill="var(--infra-token-flow)" fill-opacity=".10" stroke="var(--infra-token-flow)" />
      <g fill="currentColor" text-anchor="middle" font-size="11">
        <text x="170" y="22" font-weight="600">CTA 初始化</text>
        <text x="170" y="38" font-size="10">Load Qᵢ · Initialize m, ℓ, acc</text>
        <rect x="8" y="65" width="324" height="264" rx="8" fill="none" stroke="currentColor" stroke-opacity=".3" stroke-dasharray="5 4" />
        <text x="23" y="84" text-anchor="start" font-size="10" opacity=".8">KV loop</text>
        <template v-for="a in forwardStages" :key="a.y">
          <rect x="40" :y="a.y" width="260" height="42" rx="5" :fill="a.c" fill-opacity=".12" :stroke="a.c" />
          <text x="170" :y="a.y + 16" font-weight="600">{{ a.t }}</text>
          <text x="170" :y="a.y + 31" font-size="10">{{ a.sub }}</text>
          <template v-if="a.y !== 254"><path :d="`M170 ${a.y + 42}V${a.y + 52}`" stroke="currentColor" stroke-opacity=".6" marker-end="url(#fa2arr)" fill="none" /></template>
        </template>
        <path d="M170 49V94" fill="none" stroke="currentColor" stroke-opacity=".5" marker-end="url(#fa2arr)" />
        <path d="M170 296V313H316V116H301" fill="none" stroke="var(--infra-execution)" stroke-width="1.5" marker-end="url(#fa2arr)" />
        <text x="234" y="309" font-size="9" fill="var(--infra-execution)">next KV tile</text>
        <path d="M170 313V345" fill="none" stroke="currentColor" stroke-opacity=".6" marker-end="url(#fa2arr)" />
        <rect x="8" y="346" width="324" height="48" rx="5" fill="var(--infra-token-flow)" fill-opacity=".10" stroke="var(--infra-token-flow)" />
        <text x="170" y="364" font-weight="600">Epilogue</text>
        <text x="170" y="381" font-size="10">Oᵢ = acc / ℓ · Store Oᵢ, LSE</text>
      </g>
    </svg>
    <span class="caption">FA2 Forward 中两个 Tensor Core GEMM 被 Online Softmax 连接起来。Q 与输出累积状态跨 KV 迭代复用。</span>
  </figure>
  <figure v-else-if="view === 'data-layout'" class="fa12-figure" aria-label="CUDA 中的数据流与 layout">
    <svg viewBox="0 0 340 261" width="100%" role="img" aria-label="CUDA 中的数据流与 layout">
      <g fill="currentColor" text-anchor="middle" font-size="11">
        <rect x="6" y="5" width="328" height="36" rx="5" fill="var(--infra-weight-flow)" fill-opacity=".08" stroke="var(--infra-weight-flow)" />
        <text x="170" y="20" font-weight="600">Global Memory</text>
        <text x="170" y="34" font-size="10">Q, K, V</text>
        <path d="M170 41V63" stroke="currentColor" fill="none" />
        <text x="180" y="55" text-anchor="start" font-size="9">cp.async</text>
        <rect x="6" y="64" width="328" height="36" rx="5" fill="var(--infra-execution)" fill-opacity=".08" stroke="var(--infra-execution)" />
        <text x="170" y="79" font-weight="600">Shared Memory</text>
        <text x="170" y="93" font-size="10">Q tile / K tile / V tile</text>
        <path d="M170 100V121" stroke="currentColor" fill="none" />
        <text x="180" y="115" text-anchor="start" font-size="9">ldmatrix 等</text>
        <rect x="6" y="122" width="328" height="132" rx="5" fill="var(--infra-token-flow)" fill-opacity=".07" stroke="var(--infra-token-flow)" />
        <text x="170" y="138" font-weight="600">Registers / Tensor Core</text>
        <rect x="18" y="151" width="77" height="27" rx="3" fill="var(--infra-token-flow)" fill-opacity=".2" stroke="var(--infra-token-flow)" />
        <text x="56" y="168">MMA QKᵀ</text>
        <text x="105" y="168">→</text>
        <rect x="117" y="151" width="85" height="27" rx="3" fill="var(--infra-weight-flow)" fill-opacity=".2" stroke="var(--infra-weight-flow)" />
        <text x="159" y="168">Softmax</text>
        <text x="212" y="168">→</text>
        <rect x="224" y="151" width="98" height="27" rx="3" fill="var(--infra-weight-flow)" fill-opacity=".15" stroke="var(--infra-weight-flow)" />
        <text x="273" y="168" font-size="10">P fragment 转换</text>
        <path d="M273 178V189H63V201" stroke="currentColor" stroke-opacity=".6" fill="none" />
        <rect x="18" y="201" width="87" height="26" rx="3" fill="var(--infra-token-flow)" fill-opacity=".2" stroke="var(--infra-token-flow)" />
        <text x="61" y="218">MMA PV</text>
        <text x="118" y="218">→</text>
        <rect x="130" y="201" width="191" height="26" rx="3" fill="var(--infra-token-flow)" fill-opacity=".2" stroke="var(--infra-token-flow)" />
        <text x="225" y="218">FP32 output accumulator</text>
        <text x="170" y="244" font-size="10" opacity=".75">跨 KV 迭代保留 accumulator</text>
      </g>
    </svg>
  </figure>
  <CausalTiles v-else-if="view === 'causal'" />
  <figure v-else-if="view === 'backward'" class="fa12-figure" aria-label="Backward 的 CTA 划分">
    <svg viewBox="0 0 340 194" width="100%" role="img" aria-label="Backward 的 CTA 划分">
      <g fill="currentColor" font-size="11" text-anchor="middle">
        <text x="87" y="15" font-weight="600">Forward</text>
        <text x="252" y="15" font-weight="600">Backward</text>
        <template v-for="i in [0, 1, 2, 3, 4]" :key="i">
          <template v-for="j in [0, 1, 2, 3, 4]" :key="j">
            <rect :x="22 + j * 26" :y="29 + i * 26" width="24" height="24" rx="2" :fill="j > i ? 'currentColor' : ['var(--infra-token-flow)', 'var(--infra-execution)', 'var(--infra-weight-flow)', 'var(--infra-placement)', '#d57a85'][i]" :fill-opacity="j > i ? .035 : .55" stroke="currentColor" stroke-opacity=".12" />
            <rect :x="187 + j * 26" :y="29 + i * 26" width="24" height="24" rx="2" :fill="j > i ? 'currentColor' : ['var(--infra-token-flow)', 'var(--infra-execution)', 'var(--infra-weight-flow)', 'var(--infra-placement)', '#d57a85'][j]" :fill-opacity="j > i ? .035 : .55" stroke="currentColor" stroke-opacity=".12" />
          </template>
        </template>
        <text x="87" y="176">每个 CTA 负责 Q tile</text>
        <text x="252" y="176">每个 CTA 负责 KV tile</text>
        <text x="87" y="190" font-size="9" opacity=".7">独立得到 O</text>
        <text x="252" y="190" font-size="9" opacity=".7">独立得到 dK、dV</text>
      </g>
    </svg>
    <span class="caption">根据 FA2 原论文 Figure 2 绘制。每种颜色代表一个 CTA。</span>
  </figure>
  <TileResources v-else-if="view === 'resources'" />
  <figure v-else-if="view === 'split-kv'" class="fa12-figure" aria-label="Split-KV">
    <svg viewBox="0 0 340 181" width="100%" role="img" aria-label="Split-KV">
      <rect x="123" y="5" width="94" height="26" rx="4" fill="var(--infra-token-flow)" fill-opacity=".18" stroke="var(--infra-token-flow)" />
      <text x="170" y="22" text-anchor="middle" font-size="11" fill="currentColor">Single query</text>
      <template v-for="(c, i) in warpColors" :key="i">
        <path :d="`M170 31V39H${48 + i * 81}V48`" fill="none" :stroke="c" stroke-width="1.3" />
        <rect :x="12 + i * 81" y="48" width="72" height="33" rx="4" :fill="c" fill-opacity=".2" :stroke="c" />
        <text :x="48 + i * 81" y="61" fill="currentColor" text-anchor="middle" font-size="10">CTA {{ i }}</text>
        <text :x="48 + i * 81" y="74" fill="currentColor" text-anchor="middle" font-size="9">KV shard {{ i }}</text>
        <path :d="`M${48 + i * 81} 81V91`" :stroke="c" />
        <rect :x="12 + i * 81" y="92" width="72" height="27" rx="4" :fill="c" fill-opacity=".10" :stroke="c" />
        <text :x="48 + i * 81" y="109" text-anchor="middle" fill="currentColor" font-size="10">(m, ℓ, a)</text>
        <path :d="`M${48 + i * 81} 119V128L170 140`" :stroke="c" fill="none" />
      </template>
      <rect x="90" y="140" width="160" height="32" rx="5" fill="var(--infra-execution)" fill-opacity=".15" stroke="var(--infra-execution)" />
      <text x="170" y="154" text-anchor="middle" fill="currentColor" font-size="11" font-weight="600">Combine / Reduce</text>
      <text x="170" y="166" text-anchor="middle" fill="currentColor" font-size="9">生成最终输出 O</text>
    </svg>
  </figure>
  <figure v-else-if="view === 'efficiency'" class="fa12-figure" aria-label="Attention Kernel 在 A100 上的计算效率">
    <strong class="title">Attention Kernel 在 A100 上的计算效率</strong>
    <span class="caption">以 FP16/BF16 Tensor Core 理论峰值 312 TFLOPS 为基准。</span>
    <template v-for="a in kernelEfficiency" :key="a.name">
      <div class="row">
        <strong>{{ a.name }}</strong>
        <span class="spacer" aria-hidden="true"></span>
        <span class="text">{{ a.lo === a.hi ? `${a.hi}%` : `${a.lo}–${a.hi}%` }}</span>
      </div>
      <div style="height: 24px; background: var(--fa-track); overflow: hidden; border-radius: 4px; display: flex">
        <div :style="{ width: `${a.lo}%`, background: a.c }"></div>
        <template v-if="a.hi > a.lo">
          <div :style="{ width: `${a.hi - a.lo}%`, background: a.c }">
            <div style="height: 100%; width: 100%; background: #ffffff55"></div>
          </div>
        </template>
      </div>
    </template>
    <hr />
    <div class="grid cols-2">
      <div class="cell">
        <span class="caption">FA1 最高报告吞吐</span>
        <strong class="title metric">124</strong>
        <span class="caption">TFLOPS</span>
      </div>
      <div class="cell">
        <span class="caption">FA2 最高报告吞吐</span>
        <strong class="title metric">230</strong>
        <span class="caption">TFLOPS</span>
      </div>
    </div>
    <span class="caption">数据来自 Tri Dao 的 FA2 论文及 2023 年发布博客，并非本文独立实测。</span>
  </figure>
</template>
