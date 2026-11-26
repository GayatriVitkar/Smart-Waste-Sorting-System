from waste_perception import sim
import time

sim.simxFinish(-1)
clientID = sim.simxStart('172.31.32.1', 19999, True, True, 5000, 5)
print("clientID =", clientID)

res = sim.simxSetInt32Signal(clientID, 'pick_and_classify', 3, sim.simx_opmode_oneshot)
print("set result =", res)

# fuerza flush de comandos
sim.simxGetPingTime(clientID)

time.sleep(2)
sim.simxFinish(clientID)