<script setup lang="ts">
import { useId } from "vue"

defineProps<{ label: string }>()
const id = useId()
</script>

<template>
  <span class="fa-citation">
    <button type="button" :popovertarget="id" :aria-label="'引用来源 ' + label">{{ label }}</button>
    <span :id="id" popover="auto" class="sources"><slot /></span>
  </span>
</template>

<style scoped>
.fa-citation button {
  margin-inline-start: 0.25em;
  padding: 0.15em 0.6em;
  border: 0;
  border-radius: 1em;
  font: inherit;
  font-size: 0.75em;
  color: var(--infra-diagram-muted);
  background: var(--vp-c-bg-alt);
  cursor: pointer;
}
.sources {
  width: max-content;
  max-width: min(28rem, 85vw);
  padding: 0.75rem 1rem;
  border: 1px solid var(--infra-diagram-line);
  border-radius: 0.5rem;
  color: inherit;
  background: var(--vp-c-bg);
}
.sources :deep(a) { display: block; padding: 0.25em 0; }
</style>
