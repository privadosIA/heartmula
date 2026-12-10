namespace MusicGen.Core.Testing;

/// <summary>
/// Where a port's tests find the real checkpoint, the optional directory for listening audio and the device, each from an
/// environment variable whose name the port chooses (HeartMuLa.Net uses HEARTMULA_CKPT, HEARTMULA_AUDIO_DIR, HEARTMULA_DEVICE).
/// A port whose real-model tests are heavy on CPU passes <c>deviceRequired: true</c>: then the checkpoint counts as absent, and every real-model test
/// is skipped with a reason that names the device variable, until that variable is set (to cpu or to cuda) on purpose.
/// </summary>
public sealed class CheckpointEnvironment
{
    public string CheckpointVariable { get; }
    public string? AudioDirVariable { get; }
    public string? DeviceVariable { get; }

    /// <summary>True when the real-model tests only run if the device variable is set explicitly (there is no silent CPU default for them).</summary>
    public bool DeviceRequired { get; }

    public CheckpointEnvironment(string checkpointVariable, string? audioDirVariable = null, string? deviceVariable = null, bool deviceRequired = false)
    {
        if (deviceRequired && deviceVariable is null) throw new ArgumentException("deviceRequired needs the name of the device variable", nameof(deviceRequired));
        CheckpointVariable = checkpointVariable;
        AudioDirVariable = audioDirVariable;
        DeviceVariable = deviceVariable;
        DeviceRequired = deviceRequired;
    }

    private bool DeviceMissing => DeviceRequired && Get(DeviceVariable!) is null;

    /// <summary>
    /// The checkpoint directory (never inside the repository), or null if the variable is unset, the directory does not exist, or the device is required
    /// and its variable is unset. Everything that looks for the checkpoint (the attributes, the fixtures) therefore stays out of the way together.
    /// </summary>
    public string? Dir => !DeviceMissing && Get(CheckpointVariable) is { } d && Directory.Exists(d) ? d : null;

    /// <summary>Directory where the tests may leave audio to listen to. Without it, no test writes audio.</summary>
    public string? AudioDir => AudioDirVariable is null ? null : Get(AudioDirVariable);

    /// <summary>Device for the real-model tests: the variable's value in lower case, cpu by default.</summary>
    public string DeviceName => DeviceVariable is null ? "cpu" : Get(DeviceVariable)?.ToLowerInvariant() ?? "cpu";

    /// <summary>Skip reason when there is no checkpoint, or null when there is one.</summary>
    public string? NoCheckpointReason =>
        Dir is not null ? null
        : DeviceMissing && Get(CheckpointVariable) is { } d && Directory.Exists(d)
            ? $"{DeviceVariable} not set: the real-model tests only run on a device chosen on purpose (they take minutes to hours on CPU); set {DeviceVariable}=cpu or {DeviceVariable}=cuda"
            : $"{CheckpointVariable} not set or the directory does not exist";

    private static string? Get(string name) => Environment.GetEnvironmentVariable(name) is { Length: > 0 } v ? v : null;
}
