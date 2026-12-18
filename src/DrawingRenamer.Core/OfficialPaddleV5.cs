using System.Security.Cryptography;

namespace DrawingRenamer;

// RapidOCR's ABI-compatible ONNX conversion. Both ordered alphabets and all
// 247 parameter tensors per model were checked against PaddlePaddle v5 source.
internal static class OfficialPaddleV5
{
    internal static byte[] Load(string language) =>
        LoadFrom(Path.Combine(AppContext.BaseDirectory, "ppocr-official"), language);

    internal static byte[] LoadFrom(string folder, string language)
    {
        var expected = language switch
        {
            "eslav" => "08705D6721849B1347D26187F15A5E362C431963A2A62BFFF4FEAC578C489AAB",
            "en" => "C3461ADD59BB4323ECBA96A492AB75E06DDA42467C9E3D0C18DB5D1D21924BE8",
            _ => throw new ArgumentOutOfRangeException(nameof(language))
        };
        var path = Path.Combine(folder, $"{language}_PP-OCRv5_rec_mobile.onnx");
        if (!File.Exists(path)) throw new InvalidDataException("Нет проверенного комплекта моделей PP-OCRv5. Распакуйте весь архив пробной версии.");
        using var source = File.OpenRead(path);
        if (source.Length is < 1_000_000 or > 20_000_000)
            throw new InvalidDataException("Некорректный размер проверяемой модели PP-OCRv5.");
        var bytes = new byte[(int)source.Length];
        source.ReadExactly(bytes);
        if (Convert.ToHexString(SHA256.HashData(bytes)) != expected)
            throw new InvalidDataException("Контрольная сумма модели PP-OCRv5 не совпала. Распакуйте весь архив пробной версии.");
        // ORT receives the exact verified bytes; no fallback to another weights path.
        return bytes;
    }
}
