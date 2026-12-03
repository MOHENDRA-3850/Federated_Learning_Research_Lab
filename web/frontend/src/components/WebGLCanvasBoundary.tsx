import { Component, ReactNode, useEffect, useState } from 'react';

export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(false);

  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReduced(mq.matches);
    const handler = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener('change', handler);
    return () => mq.removeEventListener('change', handler);
  }, []);

  return reduced;
}

export function isWebGLAvailable(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return !!(
      window.WebGLRenderingContext &&
      (canvas.getContext('webgl') || canvas.getContext('experimental-webgl'))
    );
  } catch {
    return false;
  }
}

interface Props {
  children: ReactNode;
  fallbackTitle?: string;
  fallbackDescription?: string;
}

interface State {
  hasError: boolean;
}

export class WebGLCanvasBoundary extends Component<Props, State> {
  state: State = { hasError: false };

  static getDerivedStateFromError(): State {
    return { hasError: true };
  }

  render() {
    if (this.state.hasError || !isWebGLAvailable()) {
      return (
        <div className="glass-panel flex h-full w-full flex-col items-center justify-center rounded-2xl p-8 text-center">
          <div className="mb-3 h-12 w-12 rounded-full border border-emerald-400/40 bg-emerald-500/10 flex items-center justify-center">
            <span className="h-3 w-3 rounded-full bg-emerald-400" />
          </div>
          <p className="text-sm font-medium text-emerald-200">
            {this.props.fallbackTitle ?? 'Interactive 3D Canvas Unavailable'}
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-400">
            {this.props.fallbackDescription ??
              'WebGL rendering is disabled or unsupported on this device. All scientific data, equations, and interactive analytics remain fully accessible.'}
          </p>
        </div>
      );
    }

    return this.props.children;
  }
}
