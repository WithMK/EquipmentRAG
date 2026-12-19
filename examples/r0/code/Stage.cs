// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Stage
{
    public string WaitForHome(int elapsedMs, bool received)
    {
        // 스테이지 원점 복귀 지연
        return !received && elapsedMs > 420 ? "W-102" : "";
    }
}
