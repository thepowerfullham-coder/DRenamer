using System.Security.Cryptography;
using DrawingRenamer;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace DrawingRenamer.Tests;

public sealed class GostModelContractTests
{
    private const string Russian = "AA6FF770DB03FA26F8CA45EF3A5973D9D0A1F398133AC9192365F7082FF95A42";
    private const string English = "C3461ADD59BB4323ECBA96A492AB75E06DDA42467C9E3D0C18DB5D1D21924BE8";
    private static string Model(string language) =>
        Path.Combine(AppContext.BaseDirectory, "ppocr", $"{language}_PP-OCRv5_rec_mobile.onnx");

    [Fact]
    public void TheExperimentalPackagePinsTheCandidateAndKeepsEnglish()
    {
        var ru = File.ReadAllBytes(Model("eslav"));
        Assert.Equal(7911802, ru.Length);
        Assert.Equal(Russian, Convert.ToHexString(SHA256.HashData(ru)));
        Assert.True(PpOcrReader.IsReleasedModel("eslav", ru));
        Assert.False(PpOcrReader.IsReleasedModel("eslav", ru.AsSpan(0, ru.Length - 1)));
        ru[^1] ^= 1;
        Assert.False(PpOcrReader.IsReleasedModel("eslav", ru));
        Assert.Equal(English, Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Model("en")))));
    }

    [Theory]
    [InlineData(320)]
    [InlineData(641)]
    [InlineData(1280)]
    public void ExistingNativeCpuProviderAcceptsTheCandidateAndItsAlphabet(int w)
    {
        using var options = new SessionOptions { IntraOpNumThreads = 2 };
        using var session = new InferenceSession(Model("eslav"), options);
        var characters = session.ModelMetadata.CustomMetadataMap["character"].TrimEnd('\r', '\n').Split('\n').Length + 2;
        Assert.Equal(519, characters);
        var x = new DenseTensor<float>([1, 3, 48, w]);
        var plane = 48 * w;
        var pixels = x.Buffer.Span;
        // A bounded normalized 3-channel pattern within the actual recognizer's domain.
        for (int c = 0; c < 3; c++)
        for (int i = 0; i < plane; i++)
            pixels[c * plane + i] = ((i / w + i % w + c) % 17) / 8f - 1f;
        using var o = session.Run([NamedOnnxValue.CreateFromTensor(session.InputNames.Single(), x)]);
        var y = o.Single().AsTensor<float>();
        Assert.Equal(3, y.Rank);
        Assert.Equal(1, y.Dimensions[0]);
        Assert.True(y.Dimensions[1] > 0);
        Assert.Equal(characters, y.Dimensions[2]);
        var scores = PpOcrReader.BorrowScores(y);
        for (var t = 0; t < scores.Length; t += characters)
        {
            double sum = 0;
            for (var k = 0; k < characters; k++)
            {
                var value = scores[t + k];
                Assert.InRange(value, 0f, MathF.BitIncrement(MathF.BitIncrement(1f)));
                sum += value;
            }
            Assert.InRange(sum, 1d - 2e-5, 1d + 2e-5);
        }
    }
}