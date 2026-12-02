<script setup lang="ts">
import thumbnail from "../../../../flash-attn/umar-jamil.jpg"

defineProps<{ icon: "book-open" | "file-text" | "code" | "github" | "thumbnail" }>()
</script>

<template>
  <div class="fa-reading">
    <img v-if="icon === 'thumbnail'" :src="thumbnail" alt="Umar Jamil" width="116" height="65" />
    <span v-else class="symbol" aria-hidden="true">
      <svg viewBox="0 0 24 24" width="23" height="23" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round">
        <path v-if="icon === 'book-open'" d="M12 5Q7 2 2 4v15q5-2 10 1 5-3 10-1V4q-5-2-10 1v15" />
        <path v-else-if="icon === 'file-text'" d="M5 2h9l5 5v15H5z M14 2v6h5 M8 12h8 M8 16h8" />
        <path v-else-if="icon === 'code'" d="m7 6-6 6 6 6m10-12 6 6-6 6m-3-14-4 16" />
        <path v-else d="M9 20c-4 1-4-2-6-2m12 4v-3c0-1-.3-1.7-1-2 3-.4 6-1.4 6-6 0-1.3-.5-2.5-1.4-3.4.2-.9.1-2.2-.3-3.1-1.4 0-2.9 1-3.5 1.3a13 13 0 0 0-6 0C8.2 5.5 6.7 4.5 5.3 4.5c-.4.9-.5 2.2-.3 3.1A5 5 0 0 0 3.6 11c0 4.6 3 5.6 6 6-.6.4-.9 1.1-.9 2v3" />
      </svg>
    </span>
    <div class="description"><slot /></div>
  </div>
</template>

<style scoped>
.fa-reading {
  display: flex;
  gap: 0.9rem;
  align-items: flex-start;
  padding: 1rem 0;
}
.fa-reading + .fa-reading { border-top: 1px solid var(--infra-diagram-line); }
.symbol {
  flex: 0 0 44px;
  display: grid;
  place-items: center;
  height: 44px;
  border-radius: 0.4rem;
  background: var(--vp-c-bg-alt);
}
.fa-reading img { max-width: 25%; height: auto; border-radius: 0.35rem; }
.description :deep(p) { margin: 0 0 0.25rem; }
.description :deep(p:nth-child(2)) { color: var(--infra-diagram-muted); font-size: 0.85rem; }
</style>
