import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Queue & Parking Analytics Studio",
  description:
    "Local full-stack computer vision studio for pedestrian queue flow and vehicle parking telemetry.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark h-full antialiased">
      <body className="min-h-full flex flex-col bg-slate-950 text-slate-100 selection:bg-teal-500 selection:text-slate-950">
        {children}
      </body>
    </html>
  );
}
