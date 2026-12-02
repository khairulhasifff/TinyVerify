import type { Metadata } from "next";
import { TryIt } from "@/components/try-it";

export const metadata: Metadata = {
  title: "Is it the same person?",
  description: "Add an ID photo and a selfie to see if they show the same person.",
};

export default function TryPage() {
  return (
    <main className="mx-auto w-full max-w-xl px-4 pt-16 pb-16 sm:px-6 sm:pt-24">
      <h1 className="text-center text-4xl font-semibold sm:text-5xl">Is it the same person?</h1>
      <p className="mt-4 text-center text-lg text-slate">Add an ID photo and a selfie.</p>
      <div className="mt-12">
        <TryIt />
      </div>
    </main>
  );
}
