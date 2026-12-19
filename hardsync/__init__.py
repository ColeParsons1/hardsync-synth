"""HardSync: an offline software synthesizer written in pure Python.

Modules:
    osc     -- PolyBLEP oscillators (sine, saw, square, pulse, triangle)
    filter  -- RBJ cookbook biquads (lowpass, highpass, bandpass)
    env     -- linear ADSR envelope
    voice   -- two-oscillator subtractive voice with hard sync
    patch   -- JSON patch loading/validation
    render  -- note sequences and 16-bit WAV output
    demo    -- multi-part demo mix
    analysis -- aliasing measurement
"""

__version__ = "0.1.0"
