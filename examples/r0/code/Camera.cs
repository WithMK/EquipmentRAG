// Synthetic retrieval fixture. No hardware interface.
namespace Synthetic;
public class Camera
{
    public string CheckTrigger(int elapsedMs, bool received)
    {
        // 카메라 촬영 대기 초과
        return !received && elapsedMs > 180 ? "W-120" : "";
    }
}
