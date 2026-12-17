using System.Runtime.InteropServices;

namespace DrawingRenamer;

public sealed record OcrGpuAdapter(int DxgiIndex, string Name);

public static unsafe class OcrGpuAdapters
{
    private static readonly Guid FactoryInterface = new("7b7166ec-21c7-44ae-b21a-c9ae321ae369");
    private const int NotFound = unchecked((int)0x887A0002);

    public static IReadOnlyList<OcrGpuAdapter> Enumerate()
    {
        if (!OperatingSystem.IsWindows()) return [];
        try { return EnumerateWindows(); }
        catch (Exception ex) when (ex is COMException or DllNotFoundException or EntryPointNotFoundException)
        {
            // The CPU path remains usable even on a machine without DXGI.
            return [];
        }
    }

    internal static OcrGpuAdapter? FindUnique(IEnumerable<OcrGpuAdapter> adapters, string? name)
    {
        if (string.IsNullOrWhiteSpace(name)) return null;
        var matches = adapters.Where(a => string.Equals(a.Name, name, StringComparison.OrdinalIgnoreCase)).Take(2).ToArray();
        return matches.Length == 1 ? matches[0] : null;
    }

    private static IReadOnlyList<OcrGpuAdapter> EnumerateWindows()
    {
        Marshal.ThrowExceptionForHR(CreateDXGIFactory(in FactoryInterface, out var factory));
        try
        {
            // Use IDXGIFactory::EnumAdapters, the index convention used by the ORT DirectML provider.
            var enumerate = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)(*(nint**)factory)[7];
            var devices = new List<OcrGpuAdapter>();
            for (var index = 0; index < 64; index++)
            {
                nint adapter = 0;
                var hr = enumerate(factory, (uint)index, &adapter);
                if (hr == NotFound) break;
                Marshal.ThrowExceptionForHR(hr);
                try
                {
                    var getDescription = (delegate* unmanaged[Stdcall]<nint, AdapterDescription*, int>)(*(nint**)adapter)[8];
                    AdapterDescription description = default;
                    Marshal.ThrowExceptionForHR(getDescription(adapter, &description));
                    var name = new string(description.Name, 0, 128).TrimEnd('\0').Trim();
                    if (name.Length != 0) devices.Add(new(index, name));
                }
                finally { Marshal.Release(adapter); }
            }
            return devices;
        }
        finally { Marshal.Release(factory); }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct AdapterDescription
    {
        public fixed char Name[128];
        public uint VendorId, DeviceId, SubSysId, Revision;
        public nuint DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public uint LuidLow;
        public int LuidHigh;
    }

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory(in Guid riid, out nint factory);
}
