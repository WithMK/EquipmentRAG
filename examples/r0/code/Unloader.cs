// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Unloader
{
    public string CheckRelease(int elapsedMs, bool received)
    {
        // 언로더 흡착 해제 지연
        return !received && elapsedMs > 650 ? "E-105" : "";
    }
}
