import { useRef } from "react";

/**
 * Structural equality for plain option data (objects, arrays, primitives).
 *
 * Replaces per-render `JSON.stringify` keys for the provider's option props.
 * Plain objects compare key by key (an `undefined` field equals an absent
 * one, like JSON), arrays element by element, primitives with `Object.is`
 * (so `NaN` equals `NaN`). Anything else (functions, typed arrays, class
 * instances, elements) compares by identity.
 */
export function plainDataEqual(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!plainDataEqual(a[i], b[i])) return false;
    }
    return true;
  }
  if (Array.isArray(b) || !isPlainObject(a) || !isPlainObject(b)) return false;
  const ra = a as Record<string, unknown>;
  const rb = b as Record<string, unknown>;
  for (const key of Object.keys(ra)) {
    if (!plainDataEqual(ra[key], rb[key])) return false;
  }
  for (const key of Object.keys(rb)) {
    if (!(key in ra) && rb[key] !== undefined) return false;
  }
  return true;
}

/** Deep copy of plain option data (non-plain values are kept by reference). */
export function clonePlainData<T>(value: T): T {
  if (typeof value !== "object" || value === null) return value;
  if (Array.isArray(value)) return value.map((item) => clonePlainData(item)) as T;
  if (!isPlainObject(value)) return value;
  const out: Record<string, unknown> = {};
  for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
    out[key] = clonePlainData(item);
  }
  return out as T;
}

function isPlainObject(value: object): boolean {
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

/**
 * A number that changes exactly when the CONTENT of `value` changes,
 * including in-place edits of the same object (the previous content is kept
 * as a deep snapshot). Use it as an effect dependency instead of a
 * stringified key: equal content costs one structural comparison and no
 * allocation.
 */
export function useContentVersion(value: unknown): number {
  const ref = useRef<{ snapshot: unknown; version: number } | null>(null);
  const current = ref.current;
  if (current === null) {
    ref.current = { snapshot: clonePlainData(value), version: 0 };
    return 0;
  }
  if (plainDataEqual(current.snapshot, value)) return current.version;
  // Idempotent under a StrictMode double render: the second pass compares
  // against the snapshot taken by the first and keeps the version.
  const version = current.version + 1;
  ref.current = { snapshot: clonePlainData(value), version };
  return version;
}
