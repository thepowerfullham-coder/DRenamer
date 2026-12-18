using System.Runtime.InteropServices;
using DrawingRenamer;

internal sealed unsafe class BenchmarkVideoMemory : IDisposable
{
    // Match the exact EnumAdapters index used by the production ORT DirectML picker.
    private static readonly Guid Factory = new("7b7166ec-21c7-44ae-b21a-c9ae321ae369");
    private static readonly Guid Adapter3 = new("645967a4-1392-4310-a798-8053ce3e93fd");
    private nint device;
    internal ulong? DedicatedCapacityBytes { get; }
    internal ulong? LocalUsageMaxSampleBytes { get; private set; }
    internal ulong? NonLocalUsageMaxSampleBytes { get; private set; }
    internal int SuccessfulSamples { get; private set; }

    private BenchmarkVideoMemory(nint adapter3, ulong? capacity) => (device, DedicatedCapacityBytes) = (adapter3, capacity);

    internal static BenchmarkVideoMemory? TryOpen(OcrGpuAdapter selected)
    {
        if (!OperatingSystem.IsWindows() || selected.DxgiIndex < 0) return null;
        nint factory = 0, adapter = 0, newer = 0;
        try
        {
            if (CreateDXGIFactory(in Factory, out factory) < 0 || factory == 0) return null;
            var enumerate = (delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)(*(nint**)factory)[7];
            if (enumerate(factory, (uint)selected.DxgiIndex, &adapter) < 0 || adapter == 0) return null;
            var getDescription = (delegate* unmanaged[Stdcall]<nint, AdapterDescription*, int>)(*(nint**)adapter)[8];
            AdapterDescription description = default;
            if (getDescription(adapter, &description) < 0) return null;
            if (new string(description.Name, 0, 128).TrimEnd('\0').Trim() != selected.Name) return null;
            if (Marshal.QueryInterface(adapter, in Adapter3, out newer) < 0 || newer == 0)
                return new BenchmarkVideoMemory(0, (ulong)description.DedicatedVideoMemory);
            var result = new BenchmarkVideoMemory(newer, (ulong)description.DedicatedVideoMemory);
            newer = 0; // transfer the COM reference
            return result;
        }
        catch (Exception e) when (e is COMException or DllNotFoundException or EntryPointNotFoundException or PlatformNotSupportedException)
        {
            return null;
        }
        finally
        {
            if (newer != 0) Marshal.Release(newer);
            if (adapter != 0) Marshal.Release(adapter);
            if (factory != 0) Marshal.Release(factory);
        }
    }

    internal void Sample()
    {
        if (device == 0) return;
        // DXGI gives current process accounting, not device-wide activity or true peak.
        // Query outside timed recognition; no background poller changes the measured work.
        var query = (delegate* unmanaged[Stdcall]<nint, uint, int, VideoMemoryInfo*, int>)(*(nint**)device)[14];
        VideoMemoryInfo info = default;
        var local = query(device, 0, 0, &info) >= 0;
        if (local) LocalUsageMaxSampleBytes = Math.Max(LocalUsageMaxSampleBytes.GetValueOrDefault(), info.CurrentUsage);
        var nonLocal = query(device, 0, 1, &info) >= 0;
        if (nonLocal) NonLocalUsageMaxSampleBytes = Math.Max(NonLocalUsageMaxSampleBytes.GetValueOrDefault(), info.CurrentUsage);
        if (local || nonLocal) SuccessfulSamples++;
    }

    public void Dispose()
    {
        if (device == 0) return;
        Marshal.Release(device);
        device = 0;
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

    [StructLayout(LayoutKind.Sequential)]
    private struct VideoMemoryInfo
    {
        public ulong Budget, CurrentUsage, AvailableForReservation, CurrentReservation;
    }

    [DllImport("dxgi.dll", ExactSpelling = true)]
    private static extern int CreateDXGIFactory(in Guid riid, out nint factory);
}
