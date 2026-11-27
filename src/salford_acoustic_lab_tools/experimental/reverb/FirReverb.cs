using System;
using MathNet.Numerics.LinearAlgebra;

namespace SalfordAcousticLabTools.Experimental.Reverb;

/// <summary>
/// Generates simple stochastic FIR-style reverb responses.
/// </summary>
public static class FirReverb
{
    /// <summary>
    /// Generates first-order ambisonic encoder signals.
    /// The returned vectors are ordered W, X, Y, Z.
    /// </summary>
    public static Vector<double>[] RandomFoaEncoders(
        double length,
        double sampleRate,
        Random? random = null)
    {
        var sampleCount = GetSampleCount(length, sampleRate);
        random ??= Random.Shared;

        var encoders = new Vector<double>[4];
        for (var channel = 0; channel < encoders.Length; channel++)
        {
            encoders[channel] = Vector<double>.Build.Dense(sampleCount);
        }

        for (var sample = 0; sample < sampleCount; sample++)
        {
            var x = NextStandardNormal(random);
            var y = NextStandardNormal(random);
            var z = NextStandardNormal(random);
            var norm = Math.Sqrt(x * x + y * y + z * z);

            encoders[0][sample] = 1.0;
            encoders[1][sample] = x / norm;
            encoders[2][sample] = y / norm;
            encoders[3][sample] = z / norm;
        }

        return encoders;
    }

    /// <summary>
    /// Generates a Poisson-distributed, exponentially decaying reverb response.
    /// For ambisonic output, channels are ordered W, X, Y, Z. Otherwise one
    /// mono vector is returned.
    /// </summary>
    public static Vector<double>[] PoissonReverb(
        double t60,
        double sampleRate,
        double length,
        double density = 1.0,
        bool ambisonic = true,
        bool noisy = true,
        Random? random = null)
    {
        if (t60 <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(t60), "T60 must be positive.");
        }
        if (density < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(density), "Density cannot be negative.");
        }

        var sampleCount = GetSampleCount(length, sampleRate);
        random ??= Random.Shared;
        var encoders = ambisonic
            ? RandomFoaEncoders(length, sampleRate, random)
            : null;
        var channelCount = ambisonic ? 4 : 1;
        var reverb = new Vector<double>[channelCount];

        for (var channel = 0; channel < channelCount; channel++)
        {
            reverb[channel] = Vector<double>.Build.Dense(sampleCount);
        }

        var decayConstant = t60 * sampleRate / Math.Log(1000.0);
        for (var sample = 0; sample < sampleCount; sample++)
        {
            var decay = Math.Exp(-sample / decayConstant);
            if (noisy)
            {
                decay *= 0.5 + NextStandardNormal(random);
            }

            var poissonValue = SamplePoisson(density, random);
            if (ambisonic)
            {
                for (var channel = 0; channel < channelCount; channel++)
                {
                    reverb[channel][sample] = poissonValue * encoders![channel][sample] * decay;
                }
            }
            else
            {
                var sign = random.Next(2) == 0 ? -1.0 : 1.0;
                reverb[0][sample] = poissonValue * sign * decay;
            }
        }

        return reverb;
    }

    private static int GetSampleCount(double length, double sampleRate)
    {
        if (length < 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(length), "Length cannot be negative.");
        }
        if (sampleRate <= 0.0)
        {
            throw new ArgumentOutOfRangeException(nameof(sampleRate), "Sample rate must be positive.");
        }

        return checked((int)(length * sampleRate));
    }

    private static double NextStandardNormal(Random random)
    {
        var first = 1.0 - random.NextDouble();
        var second = 1.0 - random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(first)) * Math.Cos(2.0 * Math.PI * second);
    }

    private static int SamplePoisson(double mean, Random random)
    {
        if (mean == 0.0)
        {
            return 0;
        }

        var threshold = Math.Exp(-mean);
        var product = 1.0;
        var count = 0;
        do
        {
            count++;
            product *= random.NextDouble();
        }
        while (product > threshold);

        return count - 1;
    }
}