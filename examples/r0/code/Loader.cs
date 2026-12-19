// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Loader
{
    public string CheckVacuum(int elapsedMs, bool received)
    {
        // 로더 진공 감지 실패
        return !received && elapsedMs > 800 ? "E-104" : "";
    }
}
