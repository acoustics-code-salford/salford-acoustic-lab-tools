using System;
using System.Collections;
using System.Collections.Generic;
using MathNet.Numerics.LinearAlgebra;

namespace SalfordAcousticLabTools.Experimental;

/// <summary>
/// Enumerates a vector in fixed-size blocks, padding the final block with zeros.
/// </summary>
public sealed class BlockStream : IEnumerable<Vector<double>>
{
    private readonly Vector<double> data;
    private readonly int blockSize;

    public BlockStream(Vector<double> data, int blockSize = 256)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (blockSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(blockSize), "Block size must be positive.");
        }

        this.blockSize = blockSize;
        var numberOfBlocks = (data.Count + blockSize - 1) / blockSize;
        var paddedLength = numberOfBlocks * blockSize;
        this.data = data.Count == paddedLength
            ? data
            : data.Concatenate(Vector<double>.Build.Dense(paddedLength - data.Count));
    }

    public IEnumerator<Vector<double>> GetEnumerator()
    {
        for (var start = 0; start < data.Count; start += blockSize)
        {
            yield return data.SubVector(start, blockSize);
        }
    }

    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}

/// <summary>
/// Applies a block processor and combines adjacent blocks by overlap-add.
/// The processor must return at least two block lengths of output.
/// </summary>
public sealed class OverlapAdd
{
    private readonly Func<IReadOnlyDictionary<string, object?>, Vector<double>> processFunction;
    private Vector<double> overlap;

    public OverlapAdd(
        Func<IReadOnlyDictionary<string, object?>, Vector<double>> processFunction,
        int blocks = 3,
        int blockSize = 256)
    {
        ArgumentNullException.ThrowIfNull(processFunction);
        if (blocks <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(blocks), "Number of blocks must be positive.");
        }
        if (blockSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(blockSize), "Block size must be positive.");
        }

        Blocks = blocks;
        BlockSize = blockSize;
        this.processFunction = processFunction;
        overlap = Vector<double>.Build.Dense(blockSize);
    }

    public int Blocks { get; }

    public int BlockSize { get; }

    public Vector<double> Process(IReadOnlyDictionary<string, object?> kwargs)
    {
        ArgumentNullException.ThrowIfNull(kwargs);
        var result = processFunction(kwargs);
        ArgumentNullException.ThrowIfNull(result);

        if (result.Count < 2 * BlockSize)
        {
            result = result.Concatenate(
                Vector<double>.Build.Dense(2 * BlockSize - result.Count));
        }

        var output = overlap + result.SubVector(0, BlockSize);
        overlap = result.SubVector(BlockSize, BlockSize).Clone();
        return output;
    }
}
