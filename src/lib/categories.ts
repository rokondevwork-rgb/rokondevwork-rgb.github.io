/**
 * The blog's categories, in the order their tabs appear. A post picks one with `category: <id>`
 * in its front matter. The id is also its address: /blog/category/<id>/.
 */
export const CATEGORY_IDS = ["ai-series", "backend-apis", "data-engineering", "devops-security"] as const;
export type CategoryId = (typeof CATEGORY_IDS)[number];

export interface Category {
  id: CategoryId;
  name: string;
  /** One line under the page heading, and the page's description for search engines. */
  about: string;
  /** A heading colour from global.css, at least 4.5:1 on paper in both themes. */
  tone: string;
}

export const CATEGORIES: Category[] = [
  { id: "ai-series", name: "AI series", about: "Artificial intelligence explained from zero, one day at a time.", tone: "var(--h-mulberry)" },
  { id: "backend-apis", name: "Backend & APIs", about: "FastAPI, paid APIs and work that runs in the background.", tone: "var(--h-indigo)" },
  { id: "data-engineering", name: "Data engineering", about: "Pipelines, cleaning and matching data at scale.", tone: "var(--h-teal)" },
  { id: "devops-security", name: "DevOps & security", about: "Servers, access, and keeping them safe.", tone: "var(--h-clay)" },
];

export const categoryById = (id: CategoryId | undefined) => CATEGORIES.find((category) => category.id === id);
