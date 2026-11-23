"use client";

import React, { Component, ErrorInfo, ReactNode } from "react";
import { AlertCircle, RefreshCw } from "lucide-react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = {
    hasError: false,
    message: "",
  };

  public static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || "An unexpected interface error occurred.",
    };
  }

  public componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error("Uncaught runtime error:", error, errorInfo);
  }

  private handleReset = () => {
    this.setState({ hasError: false, message: "" });
  };

  public render() {
    if (this.state.hasError) {
      return (
        <div className="flex min-h-[300px] w-full flex-col items-center justify-center rounded-2xl border border-rose-500/20 bg-slate-900/80 p-8 text-center text-slate-200 shadow-xl backdrop-blur-md">
          <div className="mb-4 rounded-full bg-rose-500/10 p-4 text-rose-400">
            <AlertCircle className="h-10 w-10" />
          </div>
          <h2 className="text-xl font-semibold text-slate-100">
            Interface display error
          </h2>
          <p className="mt-2 max-w-md text-sm text-slate-400">
            {this.state.message}
          </p>
          <button
            onClick={this.handleReset}
            type="button"
            className="mt-6 inline-flex items-center gap-2 rounded-xl bg-teal-500 px-5 py-2.5 text-sm font-medium text-slate-950 transition hover:bg-teal-400 focus:outline-none focus:ring-2 focus:ring-teal-400 focus:ring-offset-2 focus:ring-offset-slate-950"
          >
            <RefreshCw className="h-4 w-4" />
            Reload component
          </button>
        </div>
      );
    }

    return this.props.children;
  }
}
