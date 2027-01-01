const form = document.getElementById("form");
const result = document.getElementById("result");

form.addEventListener("submit", async function (event) {
    event.preventDefault();   // stops the page from reloading

    const data = {
        amt: Number(document.getElementById("amt").value),
        hour: Number(document.getElementById("hour").value)
    };

    result.className = "";
    result.textContent = "Checking...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error("request failed");
        }

        const output = await response.json();

        if (output.suspicious) {
            result.className = "suspicious";
            result.textContent = "Suspicious, needs review (score " + output.score + ")";
        } else {
            result.className = "normal";
            result.textContent = "Looks normal (score " + output.score + ")";
        }
    } catch (error) {
        result.textContent = "Something went wrong, please try again.";
    }
});
