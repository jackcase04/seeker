import json
import matplotlib.pyplot as plt

with open("results/result.json") as f:
    data = json.load(f)

x_axis = []
detections = []
false_alarms = []

for k, v in data.items():
    x_axis.append(int(k))
    detections.append(v["detected"])
    false_alarms.append(v["false_alarms"])

fig, ax1 = plt.subplots(figsize=(10, 8))
ax2 = ax1.twinx()

ax1.plot(x_axis, detections, label="detections", color='green')
ax2.plot(x_axis, false_alarms, label="false_alarms", color='red')
ax2.set_yscale("log")

ax1.axvline(370.4, color="gray", linestyle="--", label="calibration threshold")
ax1.text(365, 80, "Calibration\nthreshold\n(370.4)",color="gray", ha="right", va="center")

ax1.set_xlabel("Threshold (-50 to 400)")
ax1.set_ylabel("flinches detected (%)")
ax2.set_ylabel("false alarms per hour (log)")

fig.legend(loc="upper right")

title = "Detections vs. False alarms per hour by threshold"

plt.title(title)
plt.savefig("results/" + title + '.png')
# plt.show()