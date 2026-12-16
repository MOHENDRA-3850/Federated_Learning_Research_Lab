import React, { useEffect, useState } from 'react';
import { ArrowUp } from 'lucide-react';
import { Navbar } from './components/Navbar';
import { HeroSection } from './components/HeroSection';
import { PhilosophySection } from './components/PhilosophySection';
import { ArchitectureSection } from './components/ArchitectureSection';
import { HeterogeneousSection } from './components/HeterogeneousSection';
import { DomainShiftSection } from './components/DomainShiftSection';
import { AlgorithmsSection } from './components/AlgorithmsSection';
import { MathSection } from './components/MathSection';
import { ExperimentsSection } from './components/ExperimentsSection';
import { ScientificGallerySection } from './components/ScientificGallerySection';
import { ValidationTestingSection } from './components/ValidationTestingSection';
import { LimitationsAndFooterSection } from './components/LimitationsAndFooterSection';

const BackToTopButton: React.FC = () => {
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const onScroll = () => setVisible(window.scrollY > 560);
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  if (!visible) return null;

  return (
    <button
      type="button"
      onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
      aria-label="Back to top"
      className="glass-button fixed bottom-6 right-6 z-40 rounded-full p-3"
    >
      <ArrowUp className="h-4 w-4 text-[var(--accent)]" />
    </button>
  );
};

export const App: React.FC = () => {
  return (
    <div className="min-h-screen bg-[#060807] text-[#f2f5f3]">
      <Navbar />
      <main>
        <HeroSection />
        <PhilosophySection />
        <ArchitectureSection />
        <HeterogeneousSection />
        <DomainShiftSection />
        <AlgorithmsSection />
        <MathSection />
        <ExperimentsSection />
        <ScientificGallerySection />
        <ValidationTestingSection />
        <LimitationsAndFooterSection />
      </main>
      <BackToTopButton />
    </div>
  );
};

export default App;
