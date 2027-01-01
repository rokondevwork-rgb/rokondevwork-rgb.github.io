import type { CollectionEntry } from "astro:content";
import type { CategoryId } from "./categories";

export { CATEGORIES, categoryById, type Category, type CategoryId } from "./categories";

type Post = CollectionEntry<"blog">;

/** The ten planned days of the AI series. A day opens when its day-N-*.md post is published. */
export const AI_SERIES = [
  "Introduction to AI",
  "Understanding AI",
  "Machine Learning",
  "Deep Learning",
  "Generative AI",
  "Large Language Models",
  "AI Technologies",
  "AI Agents",
  "AI Development",
  "Future of AI",
];

/** 7 for "day-7-ai-technologies", undefined for any other post. */
export function dayOf(post: Post): number | undefined {
  const day = post.id.match(/^day-(\d+)-/)?.[1];
  return day ? Number(day) : undefined;
}

/** The post's own `category`. The day-N posts belong to the AI series even without one. */
export function categoryOf(post: Post): CategoryId | undefined {
  return post.data.category ?? (dayOf(post) ? "ai-series" : undefined);
}

/** Newest first as given; the AI series reads from Day 1. */
export function postsIn(posts: Post[], id: CategoryId): Post[] {
  const own = posts.filter((post) => categoryOf(post) === id);
  return id === "ai-series" ? own.sort((a, b) => (dayOf(a) ?? 99) - (dayOf(b) ?? 99)) : own;
}

export const countIn = (posts: Post[], id: CategoryId) => posts.filter((post) => categoryOf(post) === id).length;

/** The posts either side of this one in its category, oldest to newest, and its place among them. */
export function neighboursOf(posts: Post[], post: Post) {
  const id = categoryOf(post);
  const own = id ? postsIn(posts, id) : [];
  const ordered = id === "ai-series" ? own : [...own].reverse();
  const at = ordered.findIndex((other) => other.id === post.id);
  return { previous: ordered[at - 1], next: at < 0 ? undefined : ordered[at + 1], place: at + 1, total: ordered.length };
}

/**
 * Listing text from a full title: "Day 7: AI Technologies — Tokens and RAG" gives the heading
 * "Day 7: AI Technologies" and the line "Tokens and RAG". Titles without a second half use
 * the description as the line.
 */
export function shortTitle(post: Post): { heading: string; line: string } {
  const { title, description } = post.data;
  const cut = title.includes(" — ") ? " — " : dayOf(post) ? undefined : ": ";
  const at = cut ? title.indexOf(cut) : -1;
  if (!cut || at < 0) return { heading: title, line: description };
  return { heading: title.slice(0, at), line: title.slice(at + cut.length) };
}

